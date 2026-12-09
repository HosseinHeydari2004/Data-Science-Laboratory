"""Versioned tabular data, deterministic edits and exploratory statistics."""

import csv
import io
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from charset_normalizer import from_bytes
from fastapi import UploadFile

from . import store

ROW = "__sample_id"
MAX_UPLOAD = int(os.getenv("LAB_MAX_UPLOAD_MB", "24")) * 1024**2
MAX_ROWS = int(os.getenv("LAB_MAX_ROWS", "100000"))
MAX_COLUMNS = 150


def clean(value):
    """Make numerical, array and date values safe for JSON storage."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if value is pd.NA or value is pd.NaT or isinstance(value, float) and not np.isfinite(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def parse_upload(file: UploadFile, sheet=None):
    length = file.file.seek(0, os.SEEK_END)
    file.file.seek(0)
    if not length or length > MAX_UPLOAD:
        raise ValueError(f"Upload must contain data and fit within {MAX_UPLOAD // 1024**2} MiB")
    return parse(file.file, file.filename or "", sheet)


def parse(raw, name, sheet=None):
    suffix = Path(name).suffix.lower()
    sheets = []
    stream = io.BytesIO(raw) if isinstance(raw, bytes) else raw
    if suffix in {".csv", ".tsv"}:
        sample = stream.read(65536)
        stream.seek(0)
        if b"\x00" in sample:
            raise ValueError("Invalid text file")
        probe = sample.decode("utf-8-sig", errors="replace")
        try:
            separator = (
                "\t"
                if suffix == ".tsv"
                else csv.Sniffer().sniff(probe[:8192].rsplit("\n", 1)[0] or probe, delimiters=",;\t|").delimiter
            )
        except csv.Error:
            separator = ","
        try:
            frame = pd.read_csv(stream, sep=separator, encoding="utf-8-sig", nrows=MAX_ROWS + 1)
        except UnicodeDecodeError:
            stream.seek(0)
            match = from_bytes(stream.read()).best()
            if match is None:
                raise ValueError("Cannot detect the file encoding") from None
            frame = pd.read_csv(io.StringIO(str(match)), sep=separator, nrows=MAX_ROWS + 1)
    elif suffix in {".xlsx", ".xls"}:
        with pd.ExcelFile(stream) as workbook:
            sheets = workbook.sheet_names
            frame = workbook.parse(sheet_name=sheet if sheet is not None else sheets[0], nrows=MAX_ROWS + 1)
    elif suffix == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(stream)
        if parquet.metadata.num_rows > MAX_ROWS or parquet.metadata.num_columns > MAX_COLUMNS:
            raise ValueError("Parquet exceeds the configured dimensions")
        frame = parquet.read().to_pandas()
    else:
        raise ValueError("Upload CSV, TSV, Excel or Parquet")
    frame.columns = frame.columns.map(str)
    validate_frame(frame)
    if ROW in frame:
        raise ValueError(f"{ROW} is reserved for stable sample identifiers")
    return frame, sheets


def validate_frame(frame):
    if not 0 < len(frame) <= MAX_ROWS or not 0 < len(frame.columns.drop(ROW, errors="ignore")) <= MAX_COLUMNS:
        raise ValueError(f"Datasets must contain 1–{MAX_ROWS} rows and 1–{MAX_COLUMNS} data columns")
    if not frame.columns.is_unique or any(not name.strip() for name in frame.columns):
        raise ValueError("Column names must be nonempty and unique")


def profile(frame):
    columns = [
        {"name": name, "dtype": str(series.dtype), "missing": int(series.isna().sum()), "unique": int(series.nunique())}
        for name, series in frame.items()
        if name != ROW
    ]
    return {"rows": len(frame), "columns": columns, "missing": sum(column["missing"] for column in columns)}


def frame_for(version_id, columns=None):
    store.get("version", version_id)
    return pd.read_parquet(store.artifact(version_id, "parquet"), columns=columns)


def preview(version, page, size, sort, descending, filter_column, query, exact=False):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = store.artifact(version, "parquet")
    start = page * size
    if not sort and not (filter_column and query):
        parquet = pq.ParquetFile(path)
        total = parquet.metadata.num_rows
        frames = []
        end = min(start + size, total)
        offset = 0
        for i in range(parquet.num_row_groups):
            length = parquet.metadata.row_group(i).num_rows
            if offset < end and offset + length > start:
                table = parquet.read_row_group(i)
                first = max(0, start - offset)
                frames.append(table.slice(first, min(length, end - offset) - first))
            offset += length
            if offset >= end:
                break
        records = pa.concat_tables(frames).to_pylist() if frames else []
        return {"items": clean(records), "total": total}

    filters = None
    if filter_column and query and exact:
        field = pq.read_schema(path).field(filter_column)
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            filters = [(filter_column, "=", query)]
    frame = pd.read_parquet(path, filters=filters)
    if filter_column and query and filters is None:
        text = frame[filter_column].astype("string")
        matches = text.eq(query).fillna(False) if exact else text.str.contains(query, case=False, regex=False, na=False)
        frame = frame.loc[matches]
    if sort:
        frame = frame.sort_values(sort, ascending=not descending, kind="stable")
    return {"items": clean(frame.iloc[start : start + size].to_dict("records")), "total": len(frame)}


def commit_version(dataset_id, frame, parent=None, operations=None, before=None):
    validate_frame(frame)
    identifier = uuid4().hex
    fingerprint = store.save_artifact(
        identifier, "parquet", lambda path: frame.to_parquet(path, index=False, row_group_size=8192), deduplicate=True
    )
    description = profile(frame)
    try:
        with store.engine.begin() as conn:
            version = store.create(
                "version",
                {
                    "dataset_id": dataset_id,
                    "parent": parent,
                    "fingerprint": fingerprint,
                    "operations": operations or [],
                    "before": before,
                    **description,
                },
                identifier=identifier,
                connection=conn,
            )
            store.change("dataset", dataset_id, {"current": identifier, **description}, connection=conn)
        return version
    except Exception:
        store.artifact(identifier, "parquet").unlink(missing_ok=True)
        raise


def new_dataset(name, frame, sheets, sheet):
    frame.insert(0, ROW, range(len(frame)))
    dataset = store.create("dataset", {"name": Path(name).name, "sheets": sheets, "sheet": sheet})
    try:
        commit_version(dataset["id"], frame)
    except Exception:
        store.remove("dataset", dataset["id"], statuses=["ready"])
        raise
    return store.get("dataset", dataset["id"])


def edit(frame, operations):
    result = frame.copy()
    for op in operations:
        kind, column = op["kind"], op.get("column")
        value = op.get("value")
        if column is not None and (column == ROW or column not in result):
            raise ValueError("Select an existing data column")
        if kind == "deduplicate":
            result = result.drop_duplicates(subset=result.columns.drop(ROW))
        elif kind == "drop_missing":
            result = result.dropna(subset=[column] if column else None)
        elif kind == "drop_column" and column:
            result = result.drop(columns=column)
        elif kind == "rename_column" and column and isinstance(value, str) and value != ROW:
            result = result.rename(columns={column: value})
        elif kind == "remove_rows" and isinstance(value, list):
            result = result.loc[~result[ROW].isin(value)]
        elif kind == "convert" and column:
            if value == "datetime":
                result[column] = pd.to_datetime(result[column], errors="raise")
            elif value in {"string", "Float64", "Int64", "boolean"}:
                result[column] = result[column].astype(value)
            else:
                raise ValueError("Unsupported data type")
        elif kind == "replace" and column:
            result[column] = result[column].replace(op.get("match"), value)
        elif kind == "filter" and column:
            operators = {"eq": "eq", "ne": "ne", "gt": "gt", "ge": "ge", "lt": "lt", "le": "le"}
            if op.get("operator", "eq") not in operators:
                raise ValueError("Unsupported filter operator")
            result = result.loc[getattr(result[column], op.get("operator", "eq"))(value).fillna(False)]
        elif kind in {"clip", "remove_outside"} and column and isinstance(value, list) and len(value) == 2:
            low, high = map(float, value)
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError("Supply finite lower and upper bounds in ascending order")
            if kind == "clip":
                result[column] = result[column].clip(low, high)
            else:
                result = result.loc[result[column].between(low, high) | result[column].isna()]
        elif (
            kind in {"log", "date_parts", "sum"} and column and isinstance(value, str) and value and value not in result
        ):
            if kind == "log":
                if (result[column].dropna() <= -1).any():
                    raise ValueError("log1p requires values greater than -1")
                result[value] = np.log1p(result[column])
            elif kind == "date_parts":
                dates = pd.to_datetime(result[column], errors="raise")
                names = [f"{value}_{part}" for part in ("year", "month", "day", "dayofweek")]
                if any(name in result for name in names):
                    raise ValueError("A date feature name already exists")
                for name, part in zip(names, ("year", "month", "day", "dayofweek"), strict=True):
                    result[name] = getattr(dates.dt, part)
            else:
                other = op.get("match")
                if (
                    other not in result
                    or other == ROW
                    or not all(pd.api.types.is_numeric_dtype(result[key]) for key in (column, other))
                ):
                    raise ValueError("Sum requires two numerical data columns")
                result[value] = result[column] + result[other]
        else:
            raise ValueError(f"Invalid operation or missing parameters: {kind}")
        validate_frame(result)
    return result


def numeric_summary(series):
    observed = series.dropna()
    quantiles = observed.quantile([0, 0.25, 0.5, 0.75, 1]).tolist()
    q1, q3 = quantiles[1], quantiles[3]
    spread = q3 - q1
    return clean(
        {
            "mean": observed.mean(),
            "median": observed.median(),
            "std": observed.std(),
            "min": quantiles[0],
            "max": quantiles[4],
            "quantiles": quantiles,
            "potential_outliers": int(((observed < q1 - 1.5 * spread) | (observed > q3 + 1.5 * spread)).sum()),
            "sample": observed.sample(min(len(observed), 1200), random_state=17).tolist(),
        }
    )


def csv_bytes(frame, *, header=True):
    safe = frame.copy()

    def escape(value):
        if isinstance(value, str) and (
            value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))
        ):
            return "'" + value
        return value

    safe.columns = [escape(column) for column in safe.columns]
    for column in safe.select_dtypes(include=["object", "string", "category"]):
        safe[column] = safe[column].map(escape)
    return safe.to_csv(index=False, header=header).encode("utf-8")
