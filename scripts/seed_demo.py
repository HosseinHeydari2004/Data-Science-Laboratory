"""Seed an empty local workspace through the actual API and worker."""

import io
import json
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.generate import frames

client = httpx.Client(
    base_url=os.getenv("LAB_API", "http://127.0.0.1:8000/api/v1"),
    timeout=60,
    trust_env=False,
)


def call(method, path, **kwargs):
    response = client.request(method, path, **kwargs)
    if response.is_error:
        raise RuntimeError(f"{path}: {response.status_code} {response.text}")
    return response.json()


def wait(job_id):
    for _ in range(300):
        job = call("GET", f"/jobs/{job_id}")
        if job["status"] == "completed":
            return job
        if job["status"] in {"cancelled", "failed"}:
            raise RuntimeError(job.get("error", job["status"]))
        time.sleep(0.5)
    raise RuntimeError("The worker did not finish in 150 seconds")


def train(config):
    run = call("POST", "/experiments", json=config)
    wait(run["job"])
    return run["id"]


def main():
    if call("GET", "/datasets"):
        raise RuntimeError("Seed an empty workspace to avoid duplicate demo records")
    dataset_ids = []
    inputs = None
    for name, frame in frames():
        if inputs is None:
            inputs = frame
        dataset = call(
            "POST",
            "/datasets",
            files={"file": (name, frame.to_csv(index=False).encode(), "text/csv")},
        )
        dataset_ids.append(dataset)
    primary = dataset_ids[0]
    plan = {"operations": [{"kind": "deduplicate"}]}
    call("POST", f"/versions/{primary['current']}/prepare", json=plan)
    dataset_version = call(
        "POST", f"/versions/{primary['current']}/prepare?preview=false", json=plan
    )
    features = [
        "temperature_c",
        "pressure_bar",
        "vibration_mm_s",
        "load_pct",
        "line",
        "shift",
    ]
    config = {
        "name": "Logistic baseline",
        "version": dataset_version["id"],
        "task": "binary",
        "target": "maintenance_due",
        "features": features,
        "algorithm": "Logistic Regression",
        "validation": "stratified_kfold",
        "folds": 5,
        "seed": 42,
    }
    baseline = train(config)
    challenger = train(
        {
            **config,
            "name": "Random forest",
            "algorithm": "Random Forest Classifier",
            "params": {"n_estimators": 60},
        }
    )
    regression = train(
        {
            **config,
            "name": "Sensor efficiency",
            "version": dataset_ids[2]["current"],
            "task": "regression",
            "target": "efficiency",
            "algorithm": "Ridge",
            "validation": "kfold",
        }
    )
    multiclass = train(
        {
            **config,
            "name": "Severity classification",
            "version": dataset_ids[1]["current"],
            "task": "multiclass",
            "target": "severity",
            "algorithm": "Random Forest Classifier",
            "params": {"n_estimators": 50},
        }
    )
    variant = call(
        "POST",
        "/ablations",
        json={
            "baseline": baseline,
            "name": "Robust scaling",
            "factor": "scaler",
            "value": "robust",
        },
    )
    wait(variant["job"])
    call("POST", "/compare", json=[baseline, challenger])
    cluster = train(
        {
            **config,
            "name": "Operating conditions",
            "task": "clustering",
            "target": None,
            "algorithm": "K-Means",
            "params": {"n_clusters": 3},
            "validation": "holdout",
        }
    )
    model = call(
        "POST",
        f"/models?experiment_id={baseline}",
        json={
            "name": "Maintenance classifier",
            "notes": "Five-fold logistics baseline",
            "tags": ["demo"],
        },
    )
    row = json.loads(inputs[features].iloc[0].to_json())
    call("POST", f"/models/{model['id']}/predict", json=row)
    batch = io.BytesIO(inputs[features].head(12).to_csv(index=False).encode())
    call(
        "POST",
        f"/models/{model['id']}/batch",
        files={"file": ("sample.csv", batch, "text/csv")},
    )
    explanation = wait(
        call("POST", "/explain", json={"experiment": baseline, "samples": 12})["id"]
    )
    optimization = wait(
        call(
            "POST",
            "/optimize",
            json={
                "baseline": baseline,
                "metric": "f1_macro",
                "search": {"C": [0.05, 0.2, 1, 5, 25]},
                "trials": 8,
            },
        )["id"]
    )
    print(
        json.dumps(
            {
                "dataset": primary["id"],
                "dataset_name": primary["name"],
                "version": dataset_version["id"],
                "baseline": baseline,
                "challenger": challenger,
                "ablation": variant["id"],
                "clustering": cluster,
                "regression": regression,
                "multiclass": multiclass,
                "model": model["id"],
                "explanation": explanation["id"],
                "optimization": optimization["id"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
