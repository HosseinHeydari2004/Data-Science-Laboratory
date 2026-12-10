"""Build consistent chart responses for the browser, worker, and exports."""

import json

import numpy as np
import pandas as pd

from .. import data, store
from .analysis import anomaly_chart, correlation_analysis, hypothesis_chart, multivariate, quality_chart, target_chart
from .core import PALETTES, chart_for, cleaned, profile, read_frame
from .distributions import categorical, distribution, relationships
from .schema import ChartSpec, Scope
from .temporal import finance_chart, time_chart

HANDLERS = {
    "numeric": distribution,
    "category": categorical,
    "relationship": relationships,
    "multivariate": multivariate,
    "association": correlation_analysis,
    "quality": quality_chart,
    "anomaly": anomaly_chart,
    "hypothesis": hypothesis_chart,
    "target": target_chart,
    "time": time_chart,
    "finance": finance_chart,
}


def normalize(value):
    if isinstance(value, pd.DataFrame):
        return normalize(value.to_dict("records"))
    if isinstance(value, dict):
        return {str(k): normalize(v) for k, v in value.items()}
    if isinstance(value, (np.ndarray, pd.Index, pd.Series)):
        return normalize(value.tolist())
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    return data.clean(value)


def revision_key(version, spec, kind):
    info = store.get("version", version)
    return ("eda-studio-v1", kind, version, info["fingerprint"], spec.model_dump_json())


def scoped_frame(version, scope):
    from .core import filter_frame

    frame = data.frame_for(version)
    if scope.target and scope.target not in frame:
        raise ValueError("Select a target in the active dataset.")
    return filter_frame(frame, scope.filters)


def build_profile(version, scope):
    return profile(scoped_frame(version, scope), scope.target)


def format_figure(value, spec, title):
    layout = value["layout"]
    layout["colorway"] = PALETTES[spec.palette]
    if spec.xlabel or spec.log_x:
        layout["xaxis"] = {
            **layout.get("xaxis", {}),
            **({"title": spec.xlabel} if spec.xlabel else {}),
            **({"type": "log"} if spec.log_x else {}),
        }
    if spec.ylabel or spec.log_y:
        layout["yaxis"] = {
            **layout.get("yaxis", {}),
            **({"title": spec.ylabel} if spec.ylabel else {}),
            **({"type": "log"} if spec.log_y else {}),
        }
    if spec.legend == "right":
        layout["legend"] = {"orientation": "v", "x": 1.02, "y": 1}
    elif spec.legend == "hide":
        layout["showlegend"] = False
    value["title"] = spec.title or title
    return value


def build_figure(version, spec, *, export=False):
    from .catalog import CHARTS

    candidate = CHARTS.get(spec.chart)
    frame = read_frame(version, spec, all_columns=bool(candidate and candidate.family in {"quality", "target"}))
    chart = chart_for(spec, frame)
    if frame.empty:
        raise ValueError("No rows match the current filters.")
    # Count infinities in profiles, but treat them as missing for statistical computations.
    frame = cleaned(frame)
    handler = categorical if spec.chart == "cloud_price_mix" else HANDLERS[chart.family]
    if spec.chart == "cloud_price_mix":
        spec = spec.model_copy(
            update={
                "chart": "grouped_bar",
                "aggregation": "median" if spec.aggregation == "count" else spec.aggregation,
            }
        )
    result = handler(frame, spec)
    if not result["data"] or len(result["data_rows"]) == 0:
        raise ValueError("No compatible observations are available for this chart.")
    result.update(version=version, filtered_rows=len(frame))
    if not export:
        result["chart_records"] = len(result["data_rows"])
        result.pop("data_rows")
    return normalize(format_figure(result, spec, chart.name))


def worker_analysis(payload, progress):
    version = payload["version"]
    progress("Reading the immutable dataset version", 0, 2)
    result = (
        build_profile(version, Scope.model_validate(payload["config"]))
        if payload["kind"] == "profile"
        else build_figure(version, ChartSpec.model_validate(payload["config"]))
    )
    progress("Finalizing analysis", 1, 2)
    return result


def safe_script_json(value):
    """Keep uploaded labels inside their JavaScript data literal."""
    return (
        json.dumps(normalize(value), ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
