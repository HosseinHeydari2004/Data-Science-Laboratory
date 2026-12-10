import csv
import io

import nbformat as nb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app import store
from app.eda.analysis import holm
from app.eda.catalog import CHARTS
from app.eda.engine import build_figure
from app.eda.pdf_charts import pdf_chart
from app.eda.schema import ChartSpec
from app.eda.temporal import heikin_ashi, wilder
from app.main import app
from app.worker import execute


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setattr(store, "engine", engine)
    monkeypatch.setattr(store, "ROOT", tmp_path)
    store.metadata.create_all(engine)
    return TestClient(app)


BASE = "/api/v1/eda"


def demo():
    rng = np.random.default_rng(17)
    n = 280
    i = np.arange(n)
    price = 75 + i * 0.035 + 2 * np.sin(i * 0.14) + rng.normal(0, 0.45, n)
    return pd.DataFrame(
        {
            "date": np.repeat(pd.date_range("2024-01-01", periods=n // 2).astype(str), 2),
            "price": price,
            "x": rng.normal(size=n),
            "y": price / 4 + rng.normal(0, 0.2, n),
            "z": rng.normal(size=n),
            "w": rng.normal(size=n),
            "lower": price - 2,
            "upper": price + 2,
            "open": price + 0.2,
            "high": price + 1,
            "low": price - 1,
            "close": price,
            "volume": rng.uniform(50, 500, n),
            "region": np.array(["EU", "US", "AP"])[(i // 2) % 3],
            "asset": np.where(i % 2, "Northwind", "Juniper"),
            "label": np.where(price > 78, "one", "two"),
        }
    )


def upload(workspace, frame):
    response = workspace.post("/api/v1/datasets", files={"file": ("price-series.csv", frame.to_csv(index=False))})
    assert response.status_code == 201, response.text
    return response.json()["current"]


@pytest.fixture
def dataset(workspace):
    frame = demo()
    frame.loc[::19, "z"] = np.nan
    return upload(workspace, frame)


def figure(workspace, dataset, chart, columns=None, **kwargs):
    request = {"chart": chart, "columns": columns or {}, **kwargs}
    response = workspace.post(f"{BASE}/versions/{dataset}/figure", json=request)
    assert response.status_code == 200, response.text
    return response.json()


def test_profile_recommendation_filters_and_row_links(workspace, dataset):
    version = f"{BASE}/versions/{dataset}"
    assert len(workspace.get(f"{BASE}/catalog").json()) == len(CHARTS) >= 150
    report = workspace.post(version + "/profile", json={}).json()
    assert report["rows"] == 280 and report["missing"] == 15
    assert report["types"]["time"] == 1
    assert {"histogram", "candle", "price_step", "cloud_price_mix"} <= {
        chart["chart"] for chart in report["recommendations"]
    }
    assert all(s["chart"] in CHARTS for s in report["recommendations"])
    scope = {"filters": [{"column": "__sample_id", "operator": "in_ids", "value": "4,8,10"}]}
    scatter = figure(workspace, dataset, "scatter", {"x": "x", "y": "price"}, **scope)
    assert scatter["filtered_rows"] == 3
    assert set(scatter["data"][0]["customdata"]) == {4, 8, 10}
    facet = figure(workspace, dataset, "scatter", {"x": "x", "y": "price", "facet": "region"})
    go.Figure(data=facet["data"], layout=facet["layout"])
    assert {trace["xaxis"] for trace in facet["data"]} == {"x", "x2", "x3"}
    normalized = figure(workspace, dataset, "bar", {"x": "region"}, normalization="percent", sort="label_asc")
    assert normalized["data"][0]["x"] == ["AP", "EU", "US"]
    assert sum(normalized["data"][0]["y"]) == pytest.approx(100)
    bar = figure(workspace, dataset, "histogram", {"x": "price"})
    drawing = pdf_chart(bar)
    assert drawing is not None and len(drawing.contents) > 25
    rows = workspace.post(version + "/inspect", json=[4, 10]).json()
    assert {row["__sample_id"] for row in rows["items"]} == {4, 10}
    invalid = workspace.post(version + "/figure", json={"chart": "histogram", "columns": {"x": "region"}})
    assert invalid.status_code == 422 and "compatible" in invalid.json()["detail"]


def test_financial_formulas_and_time_frequency(workspace):
    frame = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05"],
            "price": [100, 110, 99, 108.9],
            "volume": [10, 20, 30, 40],
        }
    )
    version = upload(workspace, frame)
    config = {"time": "date", "y": "price"}
    returns = figure(workspace, version, "returns", config)
    assert returns["data"][0]["y"][0] is None
    assert returns["data"][0]["y"][1:] == pytest.approx([0.1, -0.1, 0.1])
    drawdown = figure(workspace, version, "drawdown", config)["data"][0]["y"]
    assert drawdown == pytest.approx([0, 0, -0.1, -0.01])
    vwap = figure(workspace, version, "vwap", config | {"volume": "volume"})
    assert vwap["data"][1]["y"][-1] == pytest.approx(np.average(frame.price, weights=frame.volume))
    manual = upload(workspace, frame.assign(date=["01/01/2024", "02/01/2024", "04/01/2024", "05/01/2024"]))
    manually_parsed = figure(workspace, manual, "returns", config, date_format="%d/%m/%Y")
    assert manually_parsed["data"][0]["y"] == returns["data"][0]["y"]
    irregular = workspace.post(f"{BASE}/versions/{version}/figure", json={"chart": "acf", "columns": config})
    assert irregular.status_code == 422
    long = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=20).astype(str), "price": np.arange(20)})
    regular = upload(workspace, long)
    acf = figure(workspace, regular, "acf", config)
    assert acf["data"][0]["y"][0] == pytest.approx(1)
    assert figure(workspace, regular, "resampling", config)["data"][0]["y"] == [9.5]
    candle = heikin_ashi(pd.DataFrame({"open": [10, 12], "high": [14, 16], "low": [8, 10], "close": [12, 14]}))
    assert candle.open.to_list() == [11, 11]
    assert candle.close.to_list() == [11, 13]
    assert wilder(pd.Series([1.0, 2.0, 3.0, 4.0]), 3).iloc[3] == pytest.approx(8 / 3)


def test_statistical_association_outliers_and_chart_data(workspace):
    x = np.linspace(-5, 5, 80)
    version = upload(
        workspace, pd.DataFrame({"x": x, "y": 3 * x + 2, "group": ["A"] * 40 + ["B"] * 40, "flagged": [1] * 79 + [400]})
    )
    result = figure(workspace, version, "correlation", features=["x", "y"], method="spearman")
    assert np.asarray(result["data"][0]["z"]) == pytest.approx(np.ones((2, 2)))
    result = figure(workspace, version, "outlier_frequency", {"x": "flagged"}, method="iqr")
    assert result["data"][0]["y"] == [1]
    assert holm([0.01, 0.02, 0.05]).tolist() == pytest.approx([0.03, 0.04, 0.05])
    version_path = f"{BASE}/versions/{version}"
    test = workspace.post(
        version_path + "/chart.csv",
        json={"chart": "hypothesis", "columns": {"x": "x", "color": "group"}, "method": "welch_t"},
    )
    row = next(csv.DictReader(io.StringIO(test.text)))
    assert float(row["p"]) < 1e-10
    source = workspace.post(version_path + "/chart.csv?source=true", json={"chart": "histogram", "columns": {"x": "x"}})
    assert len(list(csv.DictReader(io.StringIO(source.text)))) == 80


def test_dashboard_persists_and_report_formats(workspace, dataset):
    spec = {"chart": "histogram", "columns": {"x": "price"}}
    board = {
        "name": "Rates <script>alert(1)</script>",
        "version": dataset,
        "target": "label",
        "charts": [{"key": "hist", "config": spec}],
    }
    created = workspace.post(BASE + "/dashboards", json=board)
    assert created.status_code == 201, created.text
    identifier = created.json()["id"]
    endpoint = f"{BASE}/dashboards/{identifier}"
    assert workspace.get(endpoint).json()["charts"][0]["config"]["chart"] == "histogram"
    assert workspace.patch(endpoint, json={**board, "name": "Renamed"}).json()["name"] == "Renamed"
    assert workspace.get(BASE + f"/dashboards?version={dataset}").json()[0]["id"] == identifier
    notebook = workspace.post(BASE + "/reports/ipynb", json=board)
    assert notebook.status_code == 200, notebook.text
    nb.validate(nb.reads(notebook.text, as_version=4))
    markup = workspace.post(BASE + "/reports/html", json=board)
    assert markup.status_code == 200
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in markup.text
    assert "<title>Rates <script>" not in markup.text
    pdf = workspace.post(BASE + "/reports/pdf", json=board)
    assert pdf.content.startswith(b"%PDF")
    assert workspace.post(BASE + "/reports/json", json=board).json()["version"] == dataset
    assert workspace.delete(endpoint).status_code == 204
    assert workspace.get(endpoint).status_code == 404


def test_large_scatter_is_reproducibly_bounded(workspace):
    n = 25000
    dataset = upload(workspace, pd.DataFrame({"x": np.arange(n), "y": np.arange(n) * 2}))
    first = figure(workspace, dataset, "scatter", {"x": "x", "y": "y"})
    second = figure(workspace, dataset, "scatter", {"x": "x", "y": "y"})
    assert first == second
    assert first["sample"]["total"] == n
    assert 300 <= first["sample"]["shown"] <= 10000
    assert len(first["data"][0]["customdata"]) == first["sample"]["shown"]


def test_all_data_charts_build_valid_plotly_figures(workspace, dataset):
    numeric_roles = {
        "x": "x",
        "y": "price",
        "z": "z",
        "time": "date",
        "color": "asset",
        "size": "volume",
        "symbol": "region",
    }
    actual = {}
    for key, chart in CHARTS.items():
        columns = {
            role: ("region" if role == "x" and kind == "cat" else numeric_roles.get(role, role))
            for role, kind in chart.public()["required"].items()
        }
        features = (
            (["x", "y", "z", "w"] if chart.feature_type == "num" else ["asset", "region", "label"])
            if chart.minimum_features
            else []
        )
        target = (
            ("y" if key in {"target_category", "target_nonlinear", "target_skew"} else "label")
            if chart.family == "target"
            else ""
        )
        options = {}
        if key == "hypothesis":
            columns["color"] = "asset"
        if key in {"correlation_network", "correlated_pairs"}:
            options["threshold"] = 0.005
        if key in {"forecast", "cross_correlation", "rolling_correlation"}:
            columns["x"] = "y"
        actual[key] = build_figure(
            dataset, ChartSpec(chart=key, columns=columns, features=features, target=target, **options)
        )
        go.Figure(data=actual[key]["data"], layout=actual[key]["layout"])
    assert all(figure_["chart_records"] for figure_ in actual.values())


def test_real_model_outputs_and_eda_worker(workspace, dataset):
    response = workspace.post(
        "/api/v1/experiments",
        json={
            "name": "EDA model",
            "version": dataset,
            "algorithm": "Logistic Regression",
            "task": "binary",
            "features": ["x", "price"],
            "target": "label",
            "validation": "stratified_kfold",
            "folds": 3,
        },
    )
    assert response.status_code == 202, response.text
    run = response.json()
    execute(store.claim())
    result = store.get("experiment", run["id"])
    assert result["status"] == "completed", result
    assert result["samples"][0]["probabilities"]
    for key in ("calibration", "gains", "normalized_confusion", "cv_box"):
        chart = workspace.post(BASE + "/model-figure", json={"run": run["id"], "chart": key})
        assert chart.status_code == 200, chart.text
    job = workspace.post(BASE + "/model-analysis", json={"run": run["id"], "chart": "decision_boundary"}).json()
    execute(store.claim())
    assert store.get("job", job["id"])["result"]["data"][0]["type"] == "heatmap"
    job = workspace.post(
        f"{BASE}/versions/{dataset}/analysis", json={"chart": "histogram", "columns": {"x": "x"}}
    ).json()
    execute(store.claim())
    assert store.get("job", job["id"])["result"]["version"] == dataset
