"""Reproducible service benchmark against either checkout of ML Lablator."""

import argparse
import json
import os
import platform
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkout", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--max-rss-mib", type=float)
    parser.add_argument(
        "--max-ms",
        type=json.loads,
        default={},
        help="JSON map of workload names to maximum median milliseconds",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        os.environ.update(
            LAB_STORAGE=root,
            LAB_DATABASE_URL=f"sqlite:///{root}/bench.db",
            LAB_MAX_ROWS=str(max(100000, args.rows)),
            LAB_MAX_UPLOAD_MB="128",
        )
        sys.path.insert(0, str(args.checkout.resolve() / "backend"))
        result = run(args.rows, args.repeats)
    print(json.dumps(result, indent=2))
    if args.max_rss_mib:
        assert result["peak_rss_mib"] <= args.max_rss_mib, (
            "Peak RSS exceeded the benchmark budget"
        )
    for workload, threshold in args.max_ms.items():
        measured = result["ms"][workload]["median"]
        assert measured <= threshold, f"{workload}: {measured}ms exceeded {threshold}ms"


def run(rows, repeats):
    started = time.perf_counter()
    import numpy as np
    import pandas as pd
    from app.main import app
    from app.worker import execute
    from fastapi.testclient import TestClient

    from app import data, store

    store.metadata.create_all(store.engine)
    times = {}

    def record(name, call, count=1):
        values = []
        for _ in range(count):
            start = time.perf_counter()
            value = call()
            values.append((time.perf_counter() - start) * 1000)
        times[name] = {
            "median": round(statistics.median(values), 3),
            "max": round(max(values), 3),
        }
        return value

    rng = np.random.default_rng(42)
    client = TestClient(app)
    assert client.get("/api/v1/health").is_success
    startup = (time.perf_counter() - started) * 1000
    frame = pd.DataFrame(
        rng.normal(size=(rows, 8)).round(5), columns=[f"x{i}" for i in range(8)]
    )
    frame["sector"] = np.where(frame.x1 > 0, "east", "west")
    frame["label"] = (frame.x0 + frame.x1 * 0.5 > 0).astype(int)
    content = frame.to_csv(index=False).encode()

    def api(method, path, **kwargs):
        response = client.request(method, "/api/v1" + path, **kwargs)
        response.raise_for_status()
        return response.json()

    record("parse", lambda: data.parse(content, "samples.csv"))
    dataset = record(
        "upload",
        lambda: api("POST", "/datasets", files={"file": ("samples.csv", content)}),
    )
    version = dataset["current"]
    base = f"/versions/{version}"
    record("preview_first", lambda: api("GET", base + "/rows?page=2&size=100"))
    record(
        "preview_repeat", lambda: api("GET", base + "/rows?page=2&size=100"), repeats
    )
    record(
        "filter_sort_repeat",
        lambda: api("GET", base + "/rows?filter_column=sector&q=east&sort=x0"),
        repeats,
    )
    record("eda_column_first", lambda: api("GET", base + "/eda?column=x0"))
    record("eda_column_repeat", lambda: api("GET", base + "/eda?column=x0"), repeats)
    record("eda_full_first", lambda: api("GET", base + "/eda"))
    record("eda_full_repeat", lambda: api("GET", base + "/eda"), repeats)
    result = {"rows": rows, "csv_bytes": len(content), "startup_ms": round(startup, 3)}

    if rows <= 10000:
        config = {
            "name": "Benchmark",
            "version": version,
            "algorithm": "Logistic Regression",
            "task": "binary",
            "features": ["x0", "x1", "x2", "sector"],
            "target": "label",
            "validation": "stratified_kfold",
            "folds": 4,
        }

        def training():
            item = api("POST", "/experiments", json=config)
            execute(store.claim())
            run = api("GET", f"/experiments/{item['id']}")
            assert run["status"] == "completed", run
            return run

        trained = record("train_cv", training, 3)
        second = training()
        model = api(
            "POST", f"/models?experiment_id={trained['id']}", json={"name": "Benchmark"}
        )
        samples = frame[config["features"]]
        record(
            "single_prediction",
            lambda: api(
                "POST", f"/models/{model['id']}/predict", json=samples.iloc[0].to_dict()
            ),
            repeats,
        )
        batch_path = f"/models/{model['id']}/batch"
        batch = samples.head(1000).to_csv(index=False).encode()
        record(
            "batch_1000",
            lambda: api("POST", batch_path, files={"file": ("batch.csv", batch)}),
            repeats,
        )
        record(
            "compare",
            lambda: api("POST", "/compare", json=[trained["id"], second["id"]]),
            repeats,
        )
        for i in range(100):
            store.create(
                "experiment",
                {
                    "name": f"Snapshot {i}",
                    "config": config,
                    "samples": [{"error": 0.1}] * 2000,
                },
                status="failed",
            )
        record(
            "experiment_page_104_runs",
            lambda: api("GET", "/experiments?status=failed&page=2&size=25"),
            repeats,
        )
        result["evaluation"] = {
            "split": trained["split_fingerprint"],
            "accuracy": trained["metrics"]["accuracy"],
        }
    result.update(
        ms=times,
        peak_rss_mib=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2
        ),
        python=platform.python_version(),
        machine=platform.machine(),
    )
    return result


if __name__ == "__main__":
    main()
