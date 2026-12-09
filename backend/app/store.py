"""Transactional metadata and locally generated artifacts."""

import gzip
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Column,
    Index,
    MetaData,
    String,
    Table,
    cast,
    create_engine,
    delete,
    event,
    func,
    insert,
    literal,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import OperationalError

ROOT = Path(os.getenv("LAB_STORAGE", "storage")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
DATABASE = os.getenv("LAB_DATABASE_URL", f"sqlite:///{ROOT / 'lab.db'}")
engine = create_engine(DATABASE, pool_pre_ping=True, pool_size=5, max_overflow=5)

if engine.dialect.name == "sqlite":
    engine.lab_casefold = True

    @event.listens_for(engine, "connect")
    def sqlite_settings(dbapi, _):
        dbapi.execute("PRAGMA busy_timeout=5000")
        if dbapi.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            dbapi.execute("PRAGMA journal_mode=WAL")
        dbapi.create_function("lab_casefold", 1, lambda value: (value or "").casefold(), deterministic=True)


metadata = MetaData()
records = Table(
    "records",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("kind", String(24), nullable=False),
    Column("status", String(24), nullable=False),
    Column("created", String(32), nullable=False),
    Column("data", JSON, nullable=False),
    Index("ix_records_kind_status_created", "kind", "status", "created"),
    Index("ix_records_kind_created", "kind", "created"),
)


def now():
    return datetime.now(timezone.utc).isoformat()


def unpack(row):
    return {**row.data, "id": row.id, "status": row.status, "created": row.created}


def create(kind, data, status="ready", *, identifier=None, connection=None):
    if connection is None:
        with engine.begin() as conn:
            return create(kind, data, status, identifier=identifier, connection=conn)
    identifier = identifier or uuid4().hex
    created = now()
    connection.execute(insert(records).values(id=identifier, kind=kind, status=status, created=created, data=data))
    return {**data, "id": identifier, "status": status, "created": created}


HEAVY = ("samples", "fit_sample_ids", "evaluation_sample_ids", "embedding")
_LIST_DROP = (*HEAVY, "curves", "values", "_evaluation")


def read_statement(compact=False, *, list_view=True):
    if not compact:
        return select(records)
    selected = records.c.data
    drop = _LIST_DROP if list_view else (*HEAVY, "_evaluation")
    if engine.dialect.name == "sqlite":
        selected = func.json_remove(selected, *(f"$.{key}" for key in drop), type_=JSON)
    elif engine.dialect.name == "postgresql":
        selected = cast(selected, JSONB)
        for key in drop:
            selected = selected.op("-")(literal(key, type_=String()))
    return select(records.c.id, records.c.status, records.c.created, selected.label("data"))


def get(kind, identifier, *, details=True):
    query = select(records) if details else read_statement(compact=True, list_view=False)
    with engine.connect() as conn:
        row = conn.execute(query.where(records.c.kind == kind, records.c.id == identifier)).first()
    if row is None:
        raise LookupError(f"{kind.capitalize()} does not exist")
    result = unpack(row)
    if details and result.pop("_evaluation", False):
        with gzip.open(artifact(identifier, "json.gz"), "rt", encoding="utf-8") as source:
            result.update(json.load(source))
    return result


def list_records(kind, *, compact=False):
    with engine.connect() as conn:
        rows = conn.execute(read_statement(compact).where(records.c.kind == kind).order_by(records.c.created.desc()))
        return [unpack(row) for row in rows]


def experiment_page(q, task, version, status, page, size):
    conditions = [records.c.kind == "experiment"]
    for key, value in (("task", task), ("version", version)):
        if value:
            conditions.append(records.c.data["config"][key].as_string() == value)
    if status:
        conditions.append(records.c.status == status)
    sql_search = not q or bool(getattr(engine, "lab_casefold", False))
    if q and sql_search:
        conditions.append(func.instr(func.lab_casefold(records.c.data["name"].as_string()), q.casefold()) > 0)
    query = read_statement(compact=True).where(*conditions).order_by(records.c.created.desc())
    with engine.connect() as conn:
        if sql_search:
            total = conn.scalar(select(func.count()).select_from(records).where(*conditions))
            matches = conn.execute(query.offset(page * size).limit(size))
            return {"items": [unpack(row) for row in matches], "total": total}
        # Preserve Python Unicode casefold semantics on PostgreSQL.
        matches = [unpack(row) for row in conn.execute(query) if q.casefold() in row.data["name"].casefold()]
        return {"items": matches[page * size : (page + 1) * size], "total": len(matches)}


def counts(kind):
    with engine.connect() as conn:
        return dict(
            conn.execute(
                select(records.c.status, func.count()).where(records.c.kind == kind).group_by(records.c.status)
            ).all()
        )


def persist_evaluation(identifier, result):
    heavy = {key: result.pop(key) for key in HEAVY if key in result}
    if not heavy:
        return

    encoded = json.dumps(heavy, allow_nan=False, separators=(",", ":")).encode()

    def write(path):
        with gzip.open(path, "wb", compresslevel=3) as target:
            target.write(encoded)

    save_artifact(identifier, "json.gz", write)
    result["_evaluation"] = True


def remove_experiment_artifacts(identifier):
    for extension in ("joblib", "json.gz"):
        artifact(identifier, extension).unlink(missing_ok=True)

    for temporary in ROOT.glob(f"{identifier}.*.tmp"):
        temporary.unlink(missing_ok=True)


def change(kind, identifier, patch, *, status=None, expected=None, connection=None):
    if connection is None:
        with engine.begin() as conn:
            return change(kind, identifier, patch, status=status, expected=expected, connection=conn)
    condition = (records.c.id == identifier) & (records.c.kind == kind)
    if expected is not None:
        condition &= records.c.status == expected
    row = connection.execute(select(records).where(condition).with_for_update()).first()
    if row is None:
        return None
    data = {**row.data, **patch}
    target_status = row.status if status is None else status
    result = connection.execute(update(records).where(condition).values(data=data, status=target_status))
    return {**data, "id": row.id, "status": target_status, "created": row.created} if result.rowcount else None


def remove(kind, identifier, *, statuses):
    with engine.begin() as conn:
        return conn.execute(
            delete(records).where(records.c.kind == kind, records.c.id == identifier, records.c.status.in_(statuses))
        ).rowcount


def claim():
    # The conditional update is the claim on SQLite. PostgreSQL also locks the selected row.
    try:
        with engine.begin() as conn:
            row = conn.execute(
                select(records)
                .where(records.c.kind == "job", records.c.status == "queued")
                .order_by(records.c.created)
                .limit(1)
                .with_for_update(skip_locked=True)
            ).first()
            if row:
                return change(
                    "job",
                    row.id,
                    {"started": now(), "logs": ["Worker started"]},
                    status="running",
                    expected="queued",
                    connection=conn,
                )
    except OperationalError as error:
        if "database is locked" not in str(error):
            raise
    return None


def artifact(identifier, extension):
    if len(identifier) != 32 or any(char not in "0123456789abcdef" for char in identifier):
        raise ValueError("Invalid artifact identifier")
    if extension not in {"parquet", "joblib", "csv", "json.gz"}:
        raise ValueError("Invalid artifact type")
    return ROOT / f"{identifier}.{extension}"


def save_artifact(identifier, extension, write, *, deduplicate=False):
    path = artifact(identifier, extension)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        write(temporary)
        digest = hashlib.sha256()
        with temporary.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        fingerprint = digest.hexdigest()
        if deduplicate:
            objects = ROOT / "objects"
            objects.mkdir(exist_ok=True)
            blob = objects / f"{fingerprint}.{extension}"
            try:
                os.link(temporary, blob)
            except FileExistsError:
                pass
            except OSError:
                temporary.replace(path)
                return fingerprint
            try:
                os.link(blob, path)
            except OSError:
                temporary.replace(path)
        else:
            temporary.replace(path)
        return fingerprint
    finally:
        temporary.unlink(missing_ok=True)


def recent_training_durations():
    duration = records.c.data["duration"].as_float()
    with engine.connect() as conn:
        return list(
            conn.scalars(
                select(duration)
                .where(records.c.kind == "experiment", records.c.status == "completed")
                .order_by(records.c.created.desc())
                .limit(12)
            )
        )
