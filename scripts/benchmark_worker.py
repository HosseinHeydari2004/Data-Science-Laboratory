"""Measure /health during worker-managed training, tuning, and explanation."""

import argparse
import json
import statistics
import time

import httpx
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/v1")
    parser.add_argument("--rows", type=int, default=18000)
    parser.add_argument("--expect-timeout", action="store_true")
    args = parser.parse_args()
    client = httpx.Client(base_url=args.url, trust_env=False, timeout=30)

    def call(method, path, **kwargs):
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()

    def monitor(job, expected="completed"):
        readings = []
        start = time.perf_counter()
        while time.perf_counter() - start < 120:
            current = call("GET", f"/jobs/{job}")
            if current["status"] in {"completed", "failed", "cancelled"}:
                break
            if current["status"] == "running":
                before = time.perf_counter()
                call("GET", "/health")
                readings.append((time.perf_counter() - before) * 1000)
            time.sleep(0.075)
        assert current["status"] == expected, current
        assert readings, "No health requests observed during this job"
        if expected == "failed":
            assert "execution limit" in current["error"], current
        return {
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "health_requests": len(readings),
            "median_health_ms": round(statistics.median(readings), 3),
            "max_health_ms": round(max(readings), 3),
            "job_status": current["status"],
        }

    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        rng.normal(size=(args.rows, 6)), columns=[f"x{i}" for i in range(6)]
    )
    frame["label"] = (frame.x0 + frame.x1 * 0.3 > 0).astype(int)
    dataset = call(
        "POST",
        "/datasets",
        files={"file": ("worker-bench.csv", frame.to_csv(index=False).encode())},
    )
    run = call(
        "POST",
        "/experiments",
        json={
            "name": "Worker benchmark",
            "version": dataset["current"],
            "task": "binary",
            "target": "label",
            "features": [f"x{i}" for i in range(6)],
            "algorithm": "Random Forest Classifier",
            "validation": "stratified_kfold",
            "folds": 3,
            "params": {"n_estimators": 150},
        },
    )
    output = {
        "training": monitor(
            run["job"], "failed" if args.expect_timeout else "completed"
        )
    }
    if not args.expect_timeout:
        study = call(
            "POST",
            "/optimize",
            json={
                "baseline": run["id"],
                "metric": "accuracy",
                "search": {"n_estimators": [20, 30, 40]},
                "trials": 3,
            },
        )
        output["optuna"] = monitor(study["id"])
        explanation = call(
            "POST", "/explain", json={"experiment": run["id"], "samples": 4}
        )
        output["shap"] = monitor(explanation["id"])
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
