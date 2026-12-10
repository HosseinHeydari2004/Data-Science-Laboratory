"""EDA Studio endpoints. The dataset and training APIs retain their existing contracts."""

from typing import Literal

import pandas as pd
from fastapi import APIRouter, Body
from fastapi.responses import Response, StreamingResponse

from .. import data, performance, services, store
from .catalog import CHARTS
from .core import chart_for, read_frame
from .engine import build_figure, build_profile, revision_key
from .model_charts import BACKGROUND, build_model_chart, catalog_for
from .reports import html_report, notebook_report, pdf_report, report_contents
from .schema import ChartSpec, Dashboard, ModelChart, Scope

router = APIRouter(prefix="/eda", tags=["EDA Studio"])


def attachment(payload, filename, mime):
    return Response(payload, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/catalog")
def catalog():
    return [chart.public() for chart in CHARTS.values()]


@router.post("/versions/{version}/profile")
def profile(version: str, scope: Scope):
    return performance.cached_json(revision_key(version, scope, "profile"), lambda: build_profile(version, scope))


@router.post("/versions/{version}/figure")
def figure(version: str, spec: ChartSpec):
    return performance.cached_json(revision_key(version, spec, "figure"), lambda: build_figure(version, spec))


@router.post("/versions/{version}/analysis", status_code=202)
def enqueue(version: str, spec: ChartSpec):
    store.get("version", version)
    return services.queue("eda", {"version": version, "config": spec.model_dump(), "kind": "figure"}, "EDA analysis")


@router.post("/versions/{version}/inspect")
def inspect(version: str, sample_ids: list[int] = Body(min_length=1, max_length=100)):
    frame = data.frame_for(version)
    selected = frame.loc[frame[data.ROW].isin(sample_ids)]
    return {"items": data.clean(selected.to_dict("records")), "total": len(selected)}


def csv_attachment(frame, filename):
    def chunks():
        if frame.empty:
            yield data.csv_bytes(frame)
        for offset in range(0, len(frame), 8192):
            yield data.csv_bytes(frame.iloc[offset : offset + 8192], header=offset == 0)

    return StreamingResponse(
        chunks(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


@router.post("/versions/{version}/chart.csv")
def chart_csv(version: str, spec: ChartSpec, source: bool = False):
    if source:
        frame = read_frame(version, spec)
        chart_for(spec, frame)
        return csv_attachment(frame, "eda-source.csv")
    result = build_figure(version, spec, export=True)
    return csv_attachment(pd.DataFrame(result["data_rows"]), "eda-chart.csv")


@router.get("/dashboards")
def list_boards(version: str = ""):
    return [item for item in store.list_records("eda_dashboard") if not version or item["version"] == version]


@router.post("/dashboards", status_code=201)
def create_board(board: Dashboard):
    validate_board(board)
    return store.create("eda_dashboard", board.model_dump())


@router.get("/dashboards/{identifier}")
def read_board(identifier: str):
    return store.get("eda_dashboard", identifier)


@router.patch("/dashboards/{identifier}")
def update_board(identifier: str, board: Dashboard):
    store.get("eda_dashboard", identifier)
    validate_board(board)
    result = store.change("eda_dashboard", identifier, board.model_dump())
    if result is None:
        raise LookupError("Dashboard does not exist")
    return result


@router.delete("/dashboards/{identifier}", status_code=204)
def delete_board(identifier: str):
    store.get("eda_dashboard", identifier)
    store.remove("eda_dashboard", identifier, statuses=["ready"])


def validate_board(board):
    info = store.get("version", board.version)
    names = {col["name"] for col in info["columns"]}
    if len({chart.key for chart in board.charts}) != len(board.charts):
        raise ValueError("Dashboard charts must have distinct keys.")
    if board.target and board.target not in names:
        raise ValueError("The dashboard target is absent from this version.")
    for spec in board.report_charts():
        required = {*spec.columns.values(), *spec.features, *(item.column for item in spec.filters)}
        if spec.chart not in CHARTS or not required <= names | {data.ROW}:
            raise ValueError("A dashboard chart references an unknown chart or column.")


@router.post("/reports/{format_}")
def report(format_: Literal["html", "pdf", "ipynb", "csv", "json"], board: Dashboard):
    validate_board(board)
    if format_ == "json":
        return attachment(board.model_dump_json(indent=2).encode(), "eda-dashboard.json", "application/json")
    if format_ == "csv":
        profile = build_profile(board.version, board)
        columns = pd.json_normalize(profile["columns"]).drop(columns=["levels"], errors="ignore")
        return attachment(data.csv_bytes(columns), "eda-summary.csv", "text/csv")
    result = report_contents(board)
    render, mime = {
        "html": (html_report, "text/html"),
        "pdf": (pdf_report, "application/pdf"),
        "ipynb": (notebook_report, "application/x-ipynb+json"),
    }[format_]
    return attachment(render(result), f"eda-report.{format_}", mime)


@router.get("/models/{run}/catalog")
def model_catalog(run: str):
    return catalog_for(services.completed(run, details=False))


@router.post("/model-figure")
def model_figure(spec: ModelChart):
    if spec.chart in BACKGROUND:
        raise ValueError("Run this model analysis in the background worker.")
    return build_model_chart(spec)


@router.post("/model-analysis", status_code=202)
def model_analysis(spec: ModelChart):
    services.completed(spec.run, details=False)
    return services.queue("eda_model", spec.model_dump(), "Model analysis")


@router.post("/model-chart.csv")
def model_csv(spec: ModelChart):
    result = build_model_chart(spec, export=True)
    return attachment(data.csv_bytes(pd.DataFrame(result["data_rows"])), "eda-model-chart.csv", "text/csv")
