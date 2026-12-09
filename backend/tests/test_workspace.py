import io
import json

import nbformat
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app import data, ml, store
from app.main import app
from app.worker import execute


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setattr(store, "engine", engine)
    monkeypatch.setattr(store, "ROOT", tmp_path)
    store.metadata.create_all(engine)
    return TestClient(app)


@pytest.fixture
def fixture():
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "temperature": rng.normal(size=72),
            "pressure": np.r_[np.arange(71), np.nan],
            "group": np.repeat(np.arange(12), 6),
            "date": np.repeat(pd.date_range("2025-01-01", periods=36).astype(str), 2),
            "category": np.tile(["A", "B", "C"], 24),
            "label": np.tile(["low", "medium", "high"], 24),
            "value": np.arange(72) + rng.normal(size=72),
        }
    )


def upload(client, fixture, name="training.csv"):
    result = client.post("/api/v1/datasets", files={"file": (name, fixture.to_csv(index=False))})
    assert result.status_code == 201, result.text
    return result.json()


def run(client, config):
    result = client.post("/api/v1/experiments", json=config)
    assert result.status_code == 202, result.text
    return finish(client, result.json())


def finish(client, record):
    job = store.claim()
    assert job["id"] == record["job"]
    execute(job)
    result = client.get(f"/api/v1/experiments/{record['id']}").json()
    assert result["status"] == "completed", result
    return result


def supervised(version):
    return dict(
        name="Baseline",
        version=version,
        task="multiclass",
        target="label",
        features=["temperature", "pressure", "category"],
        algorithm="Logistic Regression",
        validation="stratified_kfold",
        folds=3,
    )


def test_version_and_undo(client, fixture):
    dataset = upload(client, fixture)
    version = dataset["current"]
    assert client.get(f"/api/v1/versions/{version}/rows?size=5").json()["total"] == len(fixture)
    edit = {
        "operations": [
            {"kind": "remove_rows", "value": [0, 3]},
            {"kind": "rename_column", "column": "category", "value": "line"},
        ]
    }
    assert client.post(f"/api/v1/versions/{version}/prepare", json=edit).json()["rows"] == len(fixture) - 2
    new = client.post(f"/api/v1/versions/{version}/prepare?preview=false", json=edit).json()
    assert new["id"] != version
    assert new["parent"] == version
    base = f"/api/v1/datasets/{dataset['id']}"
    assert client.post(base + "/navigate/undo").json()["current"] == version
    assert client.post(base + "/navigate/redo").json()["current"] == new["id"]
    assert client.post(base + f"/restore/{version}").json()["current"] == version
    assert client.get(f"/api/v1/versions/{new['id']}/rows").json()["items"][0]["__sample_id"] == 1
    assert client.get(f"/api/v1/versions/{version}/eda?column=pressure").json()["missing"] == 1


def test_excel_and_validation(client, fixture):
    with io.BytesIO() as raw:
        with pd.ExcelWriter(raw, engine="openpyxl") as writer:
            fixture.head(4).to_excel(writer, sheet_name="First", index=False)
            fixture.head(9).to_excel(writer, sheet_name="Second", index=False)
        files = {"file": ("sample.xlsx", raw.getvalue())}
        assert client.post("/api/v1/sheets", files=files).json() == ["First", "Second"]
        assert client.post("/api/v1/datasets?sheet=Second", files=files).json()["rows"] == 9
    assert client.post("/api/v1/datasets", files={"file": ("a.pkl", b"sample")}).status_code == 422
    assert client.post("/api/v1/experiments", json={}).status_code == 422


def test_multiclass_ablation_registry_prediction_and_notebook(client, fixture):
    dataset = upload(client, fixture)
    config = supervised(dataset["current"])
    baseline = run(client, config)
    assert len(baseline["curves"]) == 3
    assert baseline["metrics"]["roc_auc_ovo"] > 0.8
    assert len(baseline["folds"]) == 3
    assert client.get(f"/api/v1/experiments/{baseline['id']}/samples").json()["total"] == len(fixture)
    variant_request = {"baseline": baseline["id"], "name": "Robust", "factor": "scaler", "value": "robust"}
    variant = finish(client, client.post("/api/v1/ablations", json=variant_request).json())
    compare = client.post("/api/v1/compare", json=[baseline["id"], variant["id"]]).json()["comparisons"][0]
    assert compare["compatible"]
    assert "f1_macro" in compare["fold_deltas"]
    assert list(compare["configuration"]) == ["preprocessing"]
    assert client.post("/api/v1/ablations", json={**variant_request, "value": "standard"}).status_code == 422
    model = client.post(f"/api/v1/models?experiment_id={baseline['id']}", json={"name": "Demo"}).json()
    url = f"/api/v1/models/{model['id']}"
    row = json.loads(fixture[config["features"]].iloc[0].to_json())
    prediction = client.post(url + "/predict", json=row).json()["predictions"][0]
    assert prediction["prediction"] in ["low", "medium", "high"]
    assert abs(sum(item["probability"] for item in prediction["probabilities"]) - 1) < 1e-8
    assert client.post(url + "/predict", json={"temperature": "broken"}).status_code == 422
    batch = client.post(url + "/batch?export=true", files={"file": ("input.csv", fixture.head().to_csv(index=False))})
    assert "prediction" in batch.text.splitlines()[0]
    notebook = client.get(f"/api/v1/experiments/{baseline['id']}/export?format=ipynb")
    doc = nbformat.reads(notebook.text, as_version=4)
    nbformat.validate(doc)
    for cell in doc.cells:
        if cell.cell_type == "code":
            compile(cell.source, "<export>", "exec")


def test_regression_fold_local_and_incompatible(client, fixture):
    dataset = upload(client, fixture)
    config = {
        **supervised(dataset["current"]),
        "task": "regression",
        "algorithm": "Ridge",
        "target": "value",
        "validation": "holdout",
        "features": ["temperature", "pressure"],
    }
    baseline = run(client, config)
    other = run(client, {**config, "seed": 67})
    assert baseline["metrics"]["rmse"] < 15
    compare = client.post("/api/v1/compare", json=[baseline["id"], other["id"]]).json()["comparisons"][0]
    assert not compare["compatible"]
    assert not compare["metrics"]
    saved = store.get("experiment", baseline["id"])
    frame = data.frame_for(config["version"]).set_index(data.ROW)
    import joblib

    model = joblib.load(store.artifact(saved["id"], "joblib"))
    fit = frame.loc[saved["fit_sample_ids"], "pressure"]
    assert model["preprocessing"].named_transformers_["num"]["imputer"].statistics_[1] == pytest.approx(fit.median())
    assert set(saved["fit_sample_ids"]).isdisjoint(saved["evaluation_sample_ids"])


def test_group_and_time_boundaries(fixture):
    for method, column, split_column in [("time", "date", "time"), ("group", "group", "group")]:
        conf = {"validation": method, "seed": 42, "folds": 3, split_column: column}
        for train, test in ml.partitions(fixture, fixture["label"], conf):
            assert not set(fixture.iloc[train][column]) & set(fixture.iloc[test][column])
            if method == "time":
                assert fixture.iloc[train][column].max() < fixture.iloc[test][column].min()


def test_clustering_optuna_and_cancel(client, fixture):
    dataset = upload(client, fixture)
    config = supervised(dataset["current"])
    baseline = run(client, config)
    created = client.post(
        "/api/v1/optimize",
        json={"baseline": baseline["id"], "metric": "f1_macro", "search": {"C": [0.1, 1, 10]}, "trials": 3},
    ).json()
    execute(store.claim())
    job = client.get(f"/api/v1/jobs/{created['id']}").json()
    assert job["status"] == "completed", job
    assert len(job["result"]["trials"]) == 3
    clustered = run(
        client,
        {
            **config,
            "task": "clustering",
            "target": None,
            "validation": "holdout",
            "algorithm": "K-Means",
            "params": {"n_clusters": 3},
        },
    )
    assert clustered["metrics"]["clusters"] == 3
    assert client.get(f"/api/v1/experiments/{clustered['id']}/embedding").json()["total"] == len(fixture)
    pending = client.post("/api/v1/experiments", json=config).json()
    cancelled = client.post(f"/api/v1/jobs/{pending['job']}/cancel").json()
    assert cancelled["status"] == "cancelled"
    assert client.get(f"/api/v1/experiments/{pending['id']}").json()["status"] == "cancelled"
    retry = client.post(f"/api/v1/jobs/{pending['job']}/retry").json()
    assert retry["status"] == "queued" and retry["id"] != pending["id"]


def test_shap_job(client, fixture):
    dataset = upload(client, fixture)
    baseline = run(client, supervised(dataset["current"]))
    explanation = client.post("/api/v1/explain", json={"experiment": baseline["id"], "samples": 3}).json()
    execute(store.claim())
    result = client.get(f"/api/v1/jobs/{explanation['id']}").json()
    assert result["status"] == "completed", result
    assert len(result["result"]["values"]) == 3
    assert len(result["result"]["values"][0][0]) == 3
    assert set(result["result"]["permutation"]) == set(baseline["config"]["features"])
