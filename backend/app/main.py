"""HTTP entry point for the ML Lablator workspace."""

import asyncio
import json
import os

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, File, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.routing import APIRouter

from . import data, exports, ml, performance, services, store
from .eda.routes import router as eda_router
from .schemas import Ablation, Config, Explanation, Label, Preparation, Study

app = FastAPI(title="ML Lablator API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("LAB_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)
app.add_middleware(performance.UploadLimit, maximum=data.MAX_UPLOAD)
app.add_middleware(GZipMiddleware, minimum_size=4096, compresslevel=3)
if performance.monitoring:
    app.add_middleware(performance.Timing)

api = APIRouter(prefix="/api/v1")


@app.exception_handler(ValueError)
@app.exception_handler(TypeError)
@app.exception_handler(KeyError)
@app.exception_handler(LookupError)
def handle_error(request, error):
    return JSONResponse(
        {"detail": str(error)},
        status_code=404 if isinstance(error, LookupError) and not isinstance(error, KeyError) else 422,
    )


def attachment(content, filename, media_type):
    return Response(
        content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


def select_page(values, page, size):
    return {"items": values[page * size : (page + 1) * size], "total": len(values)}


def verify_version(dataset, version):
    result = store.get("version", version)
    if result["dataset_id"] != dataset:
        raise LookupError("Version does not belong to this dataset")
    return result


def preview_limit():
    return min(100, max(1, int(os.getenv("LAB_PREVIEW_MAX_ROWS", "100"))))


@api.get("/health")
def health():
    with store.engine.connect():
        return {
            "status": "ok",
            "upload_mb": data.MAX_UPLOAD // 1024**2,
            "max_rows": data.MAX_ROWS,
            "workers": services.worker_limit(),
            "preview_rows": preview_limit(),
        }


@api.get("/system")
def system():
    if not performance.monitoring:
        return {"enabled": False}
    return {"enabled": True, **performance.snapshot(store)}


@api.get("/overview")
def overview():
    return services.overview()


@api.get("/datasets")
def datasets(q: str = ""):
    return [item for item in store.list_records("dataset") if q.casefold() in item["name"].casefold()]


@api.post("/datasets", status_code=201)
async def upload(file: UploadFile = File(), sheet: str | None = None):
    name = file.filename or ""
    try:
        frame, sheets = await run_in_threadpool(data.parse_upload, file, sheet)
    except Exception as error:
        raise ValueError(f"Unable to read dataset: {str(error)[:350]}") from error
    return await run_in_threadpool(data.new_dataset, name, frame, sheets, sheet)


@api.post("/sheets")
async def sheets(file: UploadFile = File()):
    try:
        _, names = await run_in_threadpool(data.parse_upload, file)
    except Exception as error:
        raise ValueError(f"Unable to read workbook: {str(error)[:350]}") from error
    return names


@api.patch("/datasets/{identifier}")
def rename_data(identifier: str, label: Label):
    store.get("dataset", identifier)
    return store.change("dataset", identifier, {"name": label.name})


@api.delete("/datasets/{identifier}", status_code=204)
def delete_data(identifier: str):
    store.get("dataset", identifier)
    # Historical artifacts remain accessible to experiments.
    store.remove("dataset", identifier, statuses=["ready"])


@api.get("/datasets/{identifier}/versions")
def versions(identifier: str):
    store.get("dataset", identifier)
    return [item for item in store.list_records("version") if item["dataset_id"] == identifier]


@api.post("/datasets/{identifier}/restore/{version}")
def restore(identifier: str, version: str):
    return set_version(identifier, verify_version(identifier, version))


def set_version(identifier, target):
    store.get("dataset", identifier)
    return store.change(
        "dataset", identifier, {key: target[key] for key in ("rows", "columns", "missing")} | {"current": target["id"]}
    )


@api.post("/datasets/{identifier}/navigate/{direction}")
def navigate(identifier: str, direction: str):
    dataset = store.get("dataset", identifier)
    current = store.get("version", dataset["current"])
    if direction == "undo" and current["parent"]:
        return set_version(identifier, store.get("version", current["parent"]))
    if direction == "redo":
        children = [v for v in versions(identifier) if v["parent"] == current["id"]]
        if children:
            return set_version(identifier, children[0])
    raise ValueError("There is no version in that direction")


@api.get("/versions/{version}")
def version_info(version: str):
    return store.get("version", version)


@api.get("/versions/{version}/rows")
def rows(
    version: str,
    page: int = Query(0, ge=0),
    size: int = Query(20, ge=1, le=100),
    sort: str | None = None,
    descending: bool = False,
    filter_column: str | None = None,
    q: str = Query("", max_length=256),
    exact: bool = False,
):
    info = store.get("version", version)
    columns = {column["name"] for column in info["columns"]} | {data.ROW}
    if any(column is not None and column not in columns for column in (sort, filter_column)):
        raise ValueError("Select an existing column")
    size = min(size, preview_limit())
    key = ("rows-v1", version, info["fingerprint"], page, size, sort, descending, filter_column, q, exact)
    return performance.cached_json(
        key, lambda: data.preview(version, page, size, sort, descending, filter_column, q, exact)
    )


@api.get("/versions/{version}/eda")
def eda(version: str, column: str | None = None):
    info = store.get("version", version)
    if column and column not in {field["name"] for field in info["columns"]}:
        raise ValueError("Select an existing column")
    return performance.cached_json(
        ("eda-v1", version, info["fingerprint"], column), lambda: calculate_eda(version, column)
    )


def calculate_eda(version, column):
    frame = data.frame_for(version, columns=[column] if column else None).drop(columns=data.ROW, errors="ignore")
    if column:
        series = frame[column]
        result = {
            "name": column,
            "dtype": str(series.dtype),
            "unique": int(series.nunique()),
            "missing": int(series.isna().sum()),
        }
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            result.update(data.numeric_summary(series.replace([np.inf, -np.inf], np.nan)))
        else:
            result["categories"] = {str(key): int(value) for key, value in series.value_counts().head(24).items()}
        return result
    numeric = frame.select_dtypes(include="number").iloc[:, :24]
    sample = numeric.sample(min(len(numeric), 1200), random_state=17)
    return data.clean(
        {
            "numeric": list(numeric.columns),
            "correlation": numeric.corr().to_numpy(),
            "missing": frame.isna().sum().to_dict(),
            "points": sample.to_dict("list"),
            "duplicates": int(frame.duplicated().sum()),
        }
    )


@api.post("/versions/{version}/prepare")
def prepare(version: str, plan: Preparation, preview: bool = True):
    info = store.get("version", version)
    store.get("dataset", info["dataset_id"])
    original = data.frame_for(version)
    operations = [op.model_dump() for op in plan.operations]
    result = data.edit(original, operations)
    before = data.profile(original)
    affected = list(dict.fromkeys(op["column"] for op in operations if op.get("column")))
    summary = {
        **before,
        "removed_sample_ids": data.clean(
            original.loc[~original[data.ROW].isin(result[data.ROW]), data.ROW].head(100).tolist()
        ),
        "affected_columns": affected,
    }
    if preview:
        return {**data.profile(result), "before": summary, "sample": data.clean(result.head(12).to_dict("records"))}
    return data.commit_version(info["dataset_id"], result, version, operations, summary)


@api.get("/versions/{version}/export")
def export_data(version: str, format: str = "csv"):
    store.get("version", version)
    if format == "parquet":
        return FileResponse(store.artifact(version, "parquet"), filename=f"{version}.parquet")
    import pyarrow.parquet as pq

    def generate():
        parquet = pq.ParquetFile(store.artifact(version, "parquet"))
        for index, batch in enumerate(parquet.iter_batches(batch_size=8192)):
            yield data.csv_bytes(batch.to_pandas(), header=index == 0)

    return StreamingResponse(
        generate(), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="dataset.csv"'}
    )


@api.get("/algorithms")
def algorithms(task: str = "binary"):
    return {"algorithms": list(ml.GROUPS[task]), "preprocessing": ml.PREPROCESSING, "defaults": ml.DEFAULTS}


@api.get("/parameters")
def parameters(task: str, algorithm: str):
    return performance.cached_json(("parameters-v1", task, algorithm), lambda: ml.parameter_schema(task, algorithm))


@api.get("/templates")
def templates():
    return store.list_records("template")


@api.post("/templates", status_code=201)
def template(config: Config):
    return store.create("template", {"name": config.name, "config": config.model_dump()})


@api.post("/experiments", status_code=202)
def submit(config: Config):
    return services.submit(config)


@api.get("/experiments")
def experiments(
    q: str = "",
    task: str = "",
    version: str = "",
    status: str = "",
    page: int = Query(0, ge=0),
    size: int = Query(25, ge=1, le=100),
):
    return store.experiment_page(q, task, version, status, page, size)


@api.get("/experiments/{identifier}")
def experiment(identifier: str):
    return {
        key: value
        for key, value in store.get("experiment", identifier, details=False).items()
        if key not in {"samples", "fit_sample_ids", "evaluation_sample_ids", "embedding"}
    }


@api.patch("/experiments/{identifier}")
def label_experiment(identifier: str, label: Label):
    store.get("experiment", identifier)
    return store.change("experiment", identifier, label.model_dump())


@api.delete("/experiments/{identifier}", status_code=204)
def delete_experiment(identifier: str):
    item = store.get("experiment", identifier)
    if (
        item["status"] in {"queued", "running"}
        or any(model["experiment"] == identifier for model in store.list_records("model"))
        or any(run.get("baseline") == identifier for run in store.list_records("experiment", compact=True))
    ):
        raise ValueError(
            "Finish the job and remove registered models and linked variants before deleting the experiment"
        )
    if store.remove("experiment", identifier, statuses=["completed", "failed", "cancelled"]):
        store.remove_experiment_artifacts(identifier)


@api.post("/experiments/{identifier}/rerun", status_code=202)
def rerun(identifier: str):
    item = store.get("experiment", identifier)
    return services.submit(Config.model_validate(item["config"]), item["baseline"], item["factor"])


@api.get("/experiments/{identifier}/samples")
def samples(
    identifier: str,
    actual: str | None = None,
    predicted: str | None = None,
    errors: bool = False,
    confidence: float | None = Query(None, ge=0, le=1),
    group: str | None = None,
    group_value: str | None = None,
    page: int = Query(0, ge=0),
    size: int = Query(25, ge=1, le=500),
    export: bool = False,
):
    run = services.completed(identifier)
    source = data.frame_for(run["config"]["version"]).set_index(data.ROW)
    sample_rows = run.get("samples", [])
    if group:
        groups = source[group].astype(str)
        sample_rows = [sample for sample in sample_rows if groups.loc[sample["sample_id"]] == group_value]
    selected = sorted(
        (
            row
            for row in sample_rows
            if (actual is None or str(row["actual"]) == actual)
            and (predicted is None or str(row["predicted"]) == predicted)
            and (not errors or row["error"] > 0)
            and (confidence is None or row["confidence"] is not None and row["confidence"] <= confidence)
        ),
        key=lambda row: row["error"],
        reverse=True,
    )
    if export:
        return attachment(data.csv_bytes(pd.DataFrame(selected)), "evaluation-samples.csv", "text/csv")
    result = select_page(selected, page, size)
    for row in result["items"]:
        row["features"] = data.clean(source.loc[row["sample_id"], run["config"]["features"]].to_dict())
    return result


@api.get("/experiments/{identifier}/embedding")
def embedding(identifier: str, export: bool = False):
    run = services.completed(identifier)
    points = run.get("embedding", [])
    if export:
        records = [
            {
                "sample_id": row["sample_id"],
                "cluster": row["cluster"],
                **{f"component_{i + 1}": value for i, value in enumerate(row["coordinates"])},
            }
            for row in points
        ]
        return attachment(data.csv_bytes(pd.DataFrame(records)), "embedding.csv", "text/csv")
    return {"points": points[:3500], "total": len(points), "sizes": run.get("cluster_sizes", {})}


@api.get("/experiments/{identifier}/export")
def export_run(identifier: str, format: str = "json", baseline: str | None = None):
    ids = [baseline, identifier] if baseline else [identifier]
    if format == "ipynb":
        return attachment(exports.notebook(ids), "experiment.ipynb", "application/x-ipynb+json")
    if format == "zip":
        return attachment(exports.bundle(ids), "experiment.zip", "application/zip")
    return services.compare(ids) if baseline else services.completed(identifier)


@api.get("/leaderboard")
def leaderboard():
    return services.leaderboard(store.list_records("experiment", compact=True))


@api.post("/compare")
def compare(identifiers: list[str] = Body(min_length=2, max_length=6)):
    return services.compare(identifiers)


@api.post("/ablations", status_code=202)
def ablations(request: Ablation):
    return services.ablation(request)


@api.post("/optimize", status_code=202)
def optimize(request: Study):
    return services.queue("optimize", request.model_dump(), "Optuna study")


@api.post("/explain", status_code=202)
def explain(request: Explanation):
    return services.queue("explain", request.model_dump(), "SHAP explanation")


@api.get("/jobs")
def jobs(kind: str = ""):
    return [
        {key: value for key, value in job.items() if key != "result"}
        for job in store.list_records("job")
        if not kind or job["kind"] == kind
    ]


@api.get("/jobs/{identifier}")
def job(identifier: str):
    return store.get("job", identifier)


@api.post("/jobs/{identifier}/cancel")
def cancel(identifier: str):
    current = job(identifier)
    if current["status"] not in {"queued", "running"}:
        raise ValueError("Only active jobs can be cancelled")
    with store.engine.begin() as conn:
        result = None
        for state in ("queued", "running"):
            result = store.change(
                "job", identifier, {"finished": store.now()}, status="cancelled", expected=state, connection=conn
            )
            if result:
                break
        if not result:
            raise ValueError("The job has already finished")
        if current["kind"] == "training":
            store.change(
                "experiment",
                current["payload"]["experiment"],
                {"finished": store.now()},
                status="cancelled",
                connection=conn,
            )
    return result


@api.post("/jobs/{identifier}/retry", status_code=202)
def retry(identifier: str):
    previous = job(identifier)
    if previous["status"] not in {"failed", "cancelled"}:
        raise ValueError("Retry requires a failed or cancelled job")
    if previous["kind"] == "training":
        return rerun(previous["payload"]["experiment"])
    return services.queue(previous["kind"], previous["payload"], previous["name"])


@api.get("/jobs/{identifier}/events")
def events(identifier: str):
    job(identifier)

    async def stream():
        previous = None
        while True:
            state = await run_in_threadpool(job, identifier)
            payload = json.dumps({key: value for key, value in state.items() if key != "result"})
            yield f"data: {payload}\n\n" if payload != previous else ": heartbeat\n\n"
            previous = payload
            if state["status"] in {"completed", "failed", "cancelled"}:
                break
            await asyncio.sleep(0.8)

    return StreamingResponse(
        stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@api.get("/models")
def models():
    return store.list_records("model")


@api.post("/models", status_code=201)
def register(experiment_id: str, label: Label):
    return services.register(experiment_id, label)


@api.post("/models/{identifier}/archive")
def archive(identifier: str):
    store.get("model", identifier)
    return store.change("model", identifier, {}, status="archived")


@api.delete("/models/{identifier}", status_code=204)
def delete_model(identifier: str):
    store.get("model", identifier)
    store.remove("model", identifier, statuses=["ready", "archived"])


@api.get("/models/{identifier}/artifact")
def download_model(identifier: str):
    item = store.get("model", identifier)
    return FileResponse(store.artifact(item["experiment"], "joblib"), filename="pipeline.joblib")


@api.post("/models/{identifier}/predict")
def predict(identifier: str, row: dict = Body()):
    return services.prediction(identifier, pd.DataFrame([row]))


@api.post("/models/{identifier}/batch")
async def batch(identifier: str, file: UploadFile = File(), export: bool = False):
    frame, _ = await run_in_threadpool(data.parse_upload, file)
    if len(frame) > 10000:
        raise ValueError("Batch prediction is limited to 10,000 rows")
    result = await run_in_threadpool(services.prediction, identifier, frame, include_probabilities=False)
    frame = frame.assign(prediction=[row["prediction"] for row in result["predictions"]])
    if export:
        return attachment(data.csv_bytes(frame), "predictions.csv", "text/csv")
    return {
        "total": len(frame),
        "items": data.clean(frame.head(30).to_dict("records")),
        "latency_ms": result["latency_ms"],
    }


api.include_router(eda_router)
app.include_router(api)
