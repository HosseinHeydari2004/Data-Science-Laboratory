import os

import pandas as pd
import pytest
from sqlalchemy import create_engine

from app import data, performance, store
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    engine = create_engine(f"sqlite:///{tmp_path}/lab.db")
    monkeypatch.setattr(store, "engine", engine)
    monkeypatch.setattr(store, "ROOT", tmp_path)
    store.metadata.create_all(engine)
    return TestClient(app)


def test_parquet_pagination_filter_projection_and_dedup(client):
    frame = pd.DataFrame({"n": range(8400), "category": ["A", "B"] * 4200})
    dataset = data.new_dataset("large.csv", frame, [], None)
    root = dataset["current"]
    endpoint = f"/api/v1/versions/{root}"
    page = client.get(endpoint + "/rows?page=81&size=100").json()
    assert [row["n"] for row in page["items"]] == list(range(8100, 8200))
    assert page["total"] == 8400
    assert client.get(endpoint + "/rows?page=84&size=100").json()["items"] == []
    filtered = client.get(endpoint + "/rows?filter_column=category&q=A&exact=true&sort=n&descending=true")
    assert filtered.json()["total"] == 4200
    assert filtered.json()["items"][0]["n"] == 8398
    csv_result = client.get(endpoint + "/export")
    assert csv_result.text.count("n,category") == 1
    assert len(csv_result.text.splitlines()) == 8401

    new = data.commit_version(dataset["id"], data.frame_for(root), parent=root)
    assert new["id"] != root
    assert new["fingerprint"] == store.get("version", root)["fingerprint"]
    assert os.path.samefile(store.artifact(new["id"], "parquet"), store.artifact(root, "parquet"))


def test_compact_history_supports_old_and_external_artifacts(client):
    old = store.create(
        "experiment",
        {
            "name": "Straße",
            "config": {"task": "binary", "version": "old"},
            "samples": [{"sample_id": 1}],
            "curves": ["chart"],
        },
        status="completed",
    )
    new = store.create(
        "experiment", {"name": "New", "config": {"task": "binary", "version": "new"}}, status="completed"
    )
    details = {"samples": [{"sample_id": 2}], "curves": ["new chart"]}
    store.persist_evaluation(new["id"], details)
    store.change("experiment", new["id"], details)
    assert store.get("experiment", new["id"])["samples"] == [{"sample_id": 2}]
    assert store.get("experiment", old["id"])["samples"] == [{"sample_id": 1}]
    page = client.get("/api/v1/experiments?task=binary&q=STRASSE&size=1").json()
    assert page["total"] == 1
    assert page["items"][0]["id"] == old["id"]
    assert not page["items"][0].keys() & {"samples", "curves", "_evaluation"}
    assert client.get(f"/api/v1/experiments/{new['id']}").json()["curves"] == ["new chart"]


def test_cache_size_and_identity(tmp_path, monkeypatch):
    cache = performance.ByteCache()
    cache.capacity = 600
    for i in range(10):
        assert cache.get(i, lambda: b"x" * 100) == b"x" * 100
    assert cache.stats()["entries"] == 1
    assert cache.get(9, lambda: b"incorrect") == b"x" * 100
    assert cache.stats()["hits"] == 1
    monkeypatch.setenv("LAB_SHAP_CACHE_MB", "1")
    assert performance.disk_cached_json(tmp_path, {"split": "first"}, lambda: {"prediction": 5}) == {"prediction": 5}
    assert performance.disk_cached_json(tmp_path, {"split": "first"}, lambda: {"prediction": 8}) == {"prediction": 5}
    assert performance.disk_cached_json(tmp_path, {"split": "other"}, lambda: {"prediction": 8}) == {"prediction": 8}


def test_sparse_one_hot_pipeline_preserves_probability_shape():
    from scipy.sparse import issparse

    from app import ml
    from app.schemas import Config

    frame = pd.DataFrame(
        {
            "first": [f"a{i % 20}" for i in range(120)],
            "second": [f"b{(i // 3) % 20}" for i in range(120)],
            "label": [i % 2 for i in range(120)],
            data.ROW: range(120),
        }
    )
    config = Config(
        name="Sparse",
        version="test",
        task="binary",
        target="label",
        features=["first", "second"],
        algorithm="Logistic Regression",
        folds=3,
        validation="stratified_kfold",
    ).model_dump()
    _, pipeline = ml.train(frame, config, lambda *_: None)
    prepared = ml.inputs(frame, ml.feature_schema(frame, config))
    assert issparse(pipeline[:-1].transform(prepared))
    assert ml.probabilities(pipeline, prepared, [0, 1]).shape == (120, 2)
