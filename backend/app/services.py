"""Experiment lifecycle, comparisons and trusted pipeline operations."""

import copy
import time
from collections import defaultdict
from functools import lru_cache
from importlib.metadata import version
from uuid import uuid4

import joblib
import numpy as np

from . import data, ml, performance, store
from .schemas import Config


def queue(kind, payload, name):
    return store.create(
        "job", {"kind": kind, "name": name, "payload": payload, "logs": [], "progress": [0, 0]}, "queued"
    )


def submit(config, baseline=None, factor=None):
    spec = config.model_dump()
    version = store.get("version", spec["version"])
    ml.options(spec)
    ml.parameters(spec)
    identifier = uuid4().hex
    job_id = uuid4().hex
    with store.engine.begin() as conn:
        item = store.create(
            "experiment",
            {
                "name": spec["name"],
                "config": spec,
                "dataset_id": version["dataset_id"],
                "dataset_fingerprint": version["fingerprint"],
                "job": job_id,
                "baseline": baseline,
                "factor": factor,
                "tags": [],
                "notes": "",
            },
            "queued",
            identifier=identifier,
            connection=conn,
        )
        store.create(
            "job",
            {
                "kind": "training",
                "name": spec["name"],
                "payload": {"experiment": identifier},
                "logs": [],
                "progress": [0, 0],
            },
            "queued",
            identifier=job_id,
            connection=conn,
        )
    return item


def ablation(request):
    base = completed(request.baseline)
    before = base["config"]
    if before["task"] == "clustering":
        raise ValueError("Controlled ablations require a supervised baseline")
    spec = copy.deepcopy(before)
    factor, value = request.factor, request.value
    if factor in ml.PREPROCESSING:
        spec["preprocessing"][factor] = value
        old = ml.options(before)[factor]
    elif factor == "features":
        old = before["features"]
        if (
            not isinstance(value, list)
            or not all(isinstance(item, str) for item in value)
            or len(set(old) ^ set(value)) != 1
        ):
            raise ValueError("Add or remove exactly one feature")
        ordered = [feature for feature in old if feature in value]
        ordered.extend(feature for feature in value if feature not in old)
        spec["features"] = ordered
        spec["categorical"] = [column for column in spec["categorical"] if column in ordered]
    elif factor == "algorithm":
        if before["params"]:
            raise ValueError("Use a baseline with default parameters to isolate an algorithm change")
        old = before["algorithm"]
        spec["algorithm"] = value
    else:
        schema = ml.parameter_schema(before["task"], before["algorithm"])
        if request.parameter not in schema:
            raise ValueError("Select an available parameter")
        old = before["params"].get(request.parameter, schema[request.parameter]["default"])
        spec["params"][request.parameter] = value
    if old == value:
        raise ValueError("The variant must change the selected factor")
    spec["name"] = request.name
    return submit(
        Config.model_validate(spec),
        base["id"],
        {"name": factor, "parameter": request.parameter, "before": old, "after": value},
    )


def completed(identifier, *, details=True):
    result = store.get("experiment", identifier, details=details)
    if result["status"] != "completed":
        raise ValueError("Select a completed experiment")
    return result


def compare(items):
    items = [completed(item, details=False) if isinstance(item, str) else item for item in items]
    baseline = items[0]
    keys = ("version", "task", "target", "validation")
    results = []
    for item in items[1:]:
        differences = {
            key: [baseline["config"].get(key), value]
            for key, value in item["config"].items()
            if key != "name" and baseline["config"].get(key) != value
        }
        compatible = (
            all(baseline["config"][key] == item["config"][key] for key in keys)
            and baseline["split_fingerprint"] == item["split_fingerprint"]
        )
        metrics, folds = {}, {}
        if compatible:
            for key, base_score in baseline["metrics"].items():
                other = item["metrics"].get(key)
                if base_score is not None and other is not None:
                    delta = other - base_score
                    metrics[key] = {
                        "baseline": base_score,
                        "variant": other,
                        "absolute": delta,
                        "relative_percent": 100 * delta / abs(base_score) if base_score else None,
                        "improved": (delta < 0 if key in ml.MINIMIZE else delta > 0) if delta else None,
                    }
            for key in baseline["cross_validation"].keys() & item["cross_validation"].keys():
                folds[key] = [
                    right[key] - left[key] if left.get(key) is not None and right.get(key) is not None else None
                    for left, right in zip(baseline["folds"], item["folds"], strict=True)
                ]
        results.append(
            {
                "id": item["id"],
                "compatible": compatible,
                "metrics": metrics,
                "fold_deltas": folds,
                "configuration": differences,
                "duration_difference": item["duration"] - baseline["duration"],
            }
        )
    return {
        "experiments": [
            {
                k: v
                for k, v in item.items()
                if k not in {"samples", "embedding", "fit_sample_ids", "evaluation_sample_ids"}
            }
            for item in items
        ],
        "comparisons": results,
    }


def leaderboard(experiments):
    groups = defaultdict(list)
    for item in experiments:
        config = item["config"]
        if item["status"] == "completed" and config["task"] != "clustering" and len(item["folds"]) > 1:
            groups[
                (config["version"], config["task"], config["target"], config["validation"], item["split_fingerprint"])
            ].append(item)
    return list(groups.values())


def register(source, label):
    item = completed(source, details=False)
    previous = store.list_records("model")
    number = 1 + max((row["version_number"] for row in previous if row["name"] == label.name), default=0)
    return store.create(
        "model",
        {
            **label.model_dump(),
            "experiment": source,
            "version_number": number,
            "algorithm": item["config"]["algorithm"],
            "dataset_version": item["config"]["version"],
            "metrics": item["metrics"],
            "schema": item["feature_schema"],
            "dependencies": item["dependencies"],
            "preprocessing": item["config"]["preprocessing"],
            "labels": item["labels"],
        },
    )


@lru_cache(maxsize=3)
def load_pipeline(path, modified, size):
    return joblib.load(path)


def trusted_pipeline(experiment):
    completed(experiment, details=False)
    path = store.artifact(experiment, "joblib")
    info = path.stat()
    if info.st_size > 32 * 1024**2:
        return joblib.load(path)
    return load_pipeline(path, info.st_mtime_ns, info.st_size)


def prediction(model_id, frame, *, include_probabilities=True):
    started = time.perf_counter()
    model = store.get("model", model_id)
    if model["status"] != "ready":
        raise ValueError("The model is archived")
    result = ml.predict(
        trusted_pipeline(model["experiment"]),
        frame,
        model["schema"],
        model["labels"],
        include_probabilities=include_probabilities,
    )
    performance.record(performance.inference, (time.perf_counter() - started) * 1000)
    return result


def training_frame(config):
    columns = list(dict.fromkeys([data.ROW, *config["features"], config["target"], config["group"], config["time"]]))
    return data.frame_for(config["version"], columns=[column for column in columns if column is not None])


def train_job(payload, progress):
    item = store.get("experiment", payload["experiment"])
    config = item["config"]
    frame = training_frame(config)
    device = performance.training_device(config["algorithm"])
    try:
        result, model = ml.train(frame, config, progress, device=device, model_threads=performance.threads())
    except Exception as error:
        if device != "gpu" or not any(token in str(error).casefold() for token in ("cuda", "gpu", "opencl")):
            raise
        device = "cpu"
        progress("GPU unavailable for this run. Restarting on CPU", 0, 1)
        result, model = ml.train(frame, config, progress, model_threads=performance.threads())
    if device == "gpu" and config["algorithm"].startswith("XGBoost"):
        import json

        internal = json.loads(model[-1].get_booster().save_config())
        if not internal["learner"]["generic_param"]["device"].startswith("cuda"):
            device = "cpu"
            progress("XGBoost used CPU because a CUDA device was unavailable", 1, 1)
    result["device"] = device
    progress("Saving the fitted pipeline and evaluation results", 1, 1)
    store.save_artifact(item["id"], "joblib", lambda path: joblib.dump(model, path))
    return {**result, "dependencies": ml.dependencies(), "finished": store.now()}


def optimize(payload, progress):
    import optuna

    base = completed(payload["baseline"], details=False)
    config = base["config"]
    if config["validation"] in {"holdout", "stratified"} or config["task"] == "clustering":
        raise ValueError("Optimization requires a supervised cross-validation baseline; holdout sets are excluded")
    metric = payload["metric"]
    if metric not in base["cross_validation"]:
        raise ValueError("Choose a metric available in the baseline's cross-validation results")
    search = payload["search"]
    for key, choices in search.items():
        if not isinstance(choices, list) or not 1 <= len(choices) <= 16:
            raise ValueError("Supply 1–16 discrete candidate values per parameter")
        for value in choices:
            ml.parameters({**config, "params": {key: value}})
    frame = training_frame(config)
    prepared = ml.setup(frame, config)
    study = optuna.create_study(
        direction="minimize" if metric in ml.MINIMIZE else "maximize",
        sampler=optuna.samplers.TPESampler(seed=config["seed"]),
    )

    def objective(trial):
        progress(f"Scoring trial {trial.number + 1}", trial.number, payload["trials"])
        params = {name: trial.suggest_categorical(name, choices) for name, choices in search.items()}
        candidate = {**config, "params": {**config["params"], **params}}
        result, _ = ml.train(
            frame,
            candidate,
            lambda message, *_: progress(message, trial.number, payload["trials"]),
            fit_final=False,
            predictions=False,
            prepared=prepared,
            model_threads=performance.threads(),
        )
        return result["cross_validation"][metric]["mean"]

    study.optimize(objective, n_trials=payload["trials"], timeout=payload["timeout"], catch=(ValueError,))
    trials = [{"number": t.number, "value": t.value, "params": t.params, "state": t.state.name} for t in study.trials]
    successful = [trial for trial in trials if trial["state"] == "COMPLETE"]
    if not successful:
        raise ValueError("No optimization trials completed successfully")
    importance = {}
    if len(successful) >= 3 and len({trial["value"] for trial in successful}) > 1:
        try:
            importance = optuna.importance.get_param_importances(
                study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=config["seed"])
            )
        except (ValueError, RuntimeError):
            pass
    return {
        "trials": trials,
        "best_params": study.best_params,
        "best_value": study.best_value,
        "metric": metric,
        "importance": importance,
        "config": {**config, "params": {**config["params"], **study.best_params}},
    }


def explain(payload, progress):
    item = completed(payload["experiment"])
    pipeline = store.artifact(item["id"], "joblib").stat()
    identity = {
        "schema": 1,
        "shap": version("shap"),
        "sklearn": version("scikit-learn"),
        "numpy": version("numpy"),
        "request": payload,
        "dataset": item["dataset_fingerprint"],
        "split": item.get("split_fingerprint"),
        "pipeline": [pipeline.st_mtime_ns, pipeline.st_size],
        "config": item["config"],
    }
    return performance.disk_cached_json(
        store.ROOT / "shap-cache", identity, lambda: explain_run(item, payload, progress)
    )


def explain_run(item, payload, progress):
    import shap
    from sklearn.inspection import permutation_importance

    config = item["config"]
    if config["task"] == "clustering":
        raise ValueError("SHAP currently requires a supervised experiment")
    pipeline = trusted_pipeline(item["id"])
    frame = data.frame_for(config["version"]).set_index(data.ROW)
    matrix = ml.inputs(frame, item["feature_schema"])
    background = matrix.loc[item["fit_sample_ids"]].sample(
        n=min(20, len(item["fit_sample_ids"])), random_state=config["seed"]
    )
    ids = list(dict.fromkeys(item["evaluation_sample_ids"]))
    if payload["sample_id"] is not None:
        if payload["sample_id"] not in ids:
            raise ValueError("Choose an evaluated sample")
        ids = [payload["sample_id"]]
    else:
        ids = ids[: payload["samples"]]
    selected = matrix.loc[ids]
    preprocess = pipeline[:-1]
    names = preprocess.get_feature_names_out()
    if len(names) > 160:
        raise ValueError("SHAP supports at most 160 transformed feature columns")
    estimator = pipeline[-1]
    predictor = estimator.predict_proba if item["labels"] and hasattr(estimator, "predict_proba") else estimator.predict
    progress("Computing SHAP permutation attributions", 0, 2)

    def dense(value):
        return value.toarray() if hasattr(value, "toarray") else value

    explainer = shap.PermutationExplainer(
        predictor, dense(preprocess.transform(background)), feature_names=list(names), seed=config["seed"]
    )
    result = explainer(dense(preprocess.transform(selected)), max_evals=2 * len(names) + 1, silent=True)
    values = result.values
    importance = np.abs(values).mean(axis=(0, 2) if values.ndim == 3 else 0)
    progress("Computing permutation importance", 1, 2)
    sample = frame.loc[list(dict.fromkeys(item["evaluation_sample_ids"]))].head(200)
    y = sample[config["target"]].to_numpy()
    if item["labels"]:
        mapping = {label: index for index, label in enumerate(item["labels"])}
        y = sample[config["target"]].map(mapping).to_numpy()
    perm = permutation_importance(
        pipeline,
        ml.inputs(sample, item["feature_schema"]),
        y,
        scoring="accuracy" if item["labels"] else "neg_mean_absolute_error",
        n_repeats=3,
        random_state=config["seed"],
        n_jobs=1,
    )
    return data.clean(
        {
            "experiment": item["id"],
            "features": names,
            "sample_ids": ids,
            "values": values,
            "feature_values": result.data,
            "base_values": result.base_values,
            "classes": item["labels"],
            "importance": dict(zip(names, importance, strict=True)),
            "permutation": dict(zip(config["features"], perm.importances_mean, strict=True)),
            "evaluation_note": "Cross-validation pipelines refit on all eligible data. Permutation scores from these pipelines are descriptive.",
        }
    )


def overview():
    datasets = store.list_records("dataset")
    experiments = store.list_records("experiment", compact=True)
    models = store.list_records("model")
    versions = store.list_records("version")
    daily = defaultdict(lambda: {"datasets": 0, "training": 0})
    for subset, key in ((datasets, "datasets"), (experiments, "training")):
        for record in subset:
            daily[record["created"][:10]][key] += 1
    return {
        "datasets": len(datasets),
        "versions": len(versions),
        "experiments": len(experiments),
        "completed": sum(x["status"] == "completed" for x in experiments),
        "failed": sum(x["status"] == "failed" for x in experiments),
        "models": sum(x["status"] == "ready" for x in models),
        "recent": experiments[:5],
        "groups": [
            {
                "runs": len(group),
                "task": group[0]["config"]["task"],
                "best": max(
                    group,
                    key=lambda x: (
                        x["cross_validation"]
                        .get("f1_macro", {})
                        .get("mean", -x["cross_validation"].get("rmse", {}).get("mean", float("inf")))
                    ),
                )["name"],
            }
            for group in leaderboard(experiments)
        ][:8],
        "activity": [{"date": date, **counts} for date, counts in sorted(daily.items())][-14:],
    }


def worker_limit():
    return performance.workers()
