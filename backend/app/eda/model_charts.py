"""Charts derived from persisted evaluations and bounded analysis of trusted pipelines."""

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.base import clone
from sklearn.calibration import calibration_curve

from .. import data, ml, services, store
from .core import heat, line, plot, points, sampled, trace
from .engine import normalize
from .schema import ModelChart

CLASSIFICATION = (
    "confusion",
    "normalized_confusion",
    "roc",
    "precision_recall",
    "lift",
    "gains",
    "calibration",
    "confidence",
    "class_probability",
    "decision_boundary",
)
REGRESSION = (
    "actual_predicted",
    "residual",
    "residual_distribution",
    "prediction_error",
    "residual_feature",
    "group_error",
    "prediction_interval",
)
CLUSTER = (
    "cluster_scatter",
    "cluster_sizes",
    "cluster_centroids",
    "silhouette",
    "silhouette_distribution",
    "cluster_distances",
    "pca_projection",
    "tsne_projection",
    "umap_projection",
    "explained_variance",
    "feature_contribution",
)
COMPARISON = (
    "metric_comparison",
    "cv_box",
    "cv_violin",
    "training_time",
    "performance_complexity",
    "model_ranking",
    "hyperparameter_sensitivity",
    "baseline_variant",
    "metric_delta",
    "feature_removal",
    "feature_addition",
    "preprocessing_comparison",
    "hyperparameter_impact",
)
EXPLANATION = (
    "shap_summary",
    "shap_beeswarm",
    "shap_waterfall",
    "shap_dependence",
    "permutation_importance",
    "partial_dependence",
    "ice",
)
BACKGROUND = {
    "learning_curve",
    "validation_curve",
    "decision_boundary",
    "partial_dependence",
    "ice",
    "silhouette",
    "silhouette_distribution",
}


def catalog_for(run):
    config = run["config"]
    task = config["task"]
    if task == "clustering":
        choices = [kind for kind in CLUSTER if not kind.endswith("_projection") or kind.startswith(config["reduction"])]
        choices += ["training_time", "metric_comparison"]
    else:
        choices = [
            *(REGRESSION if task == "regression" else CLASSIFICATION),
            *COMPARISON,
            *EXPLANATION,
            "learning_curve",
            "validation_curve",
        ]
        choices = [
            kind
            for kind in choices
            if kind != "decision_boundary"
            or len(config["features"]) == 2
            and all(field["kind"] == "number" for field in run["feature_schema"].values())
        ]
        if task == "regression":
            choices.remove("prediction_interval")  # Current training jobs do not produce prediction intervals.
    return {
        "charts": [{"id": chart, "background": chart in BACKGROUND} for chart in choices],
        "metrics": list(run.get("metrics", {})),
        "features": config["features"],
        "labels": run.get("labels", []),
        "task": task,
        "version": config["version"],
    }


def classification(run, spec, sample):
    kind = spec.chart
    labels = run["labels"]
    if not labels:
        raise ValueError("Select a classification experiment.")
    if kind in {"confusion", "normalized_confusion"}:
        count = np.asarray(run["confusion"])
        display = count
        if kind == "normalized_confusion":
            totals = count.sum(axis=1, keepdims=True)
            display = np.divide(count, totals, out=np.zeros_like(count, dtype=float), where=totals != 0)
        return plot(
            [heat(labels, labels, display, colorscale="Purples", text=display.round(3), texttemplate="%{text}")],
            pd.DataFrame(display, columns=[str(label) for label in labels], index=labels)
            .rename_axis("actual")
            .reset_index(),
            layout={"xaxis": {"title": "Predicted"}, "yaxis": {"title": "Actual"}},
        )
    if kind in {"roc", "precision_recall"}:
        curves = run.get("curves", [])
        keys = ("fpr", "tpr") if kind == "roc" else ("recall", "precision")
        return plot(
            [line(curve[keys[0]], curve[keys[1]], str(curve["label"])) for curve in curves],
            [
                {"label": curve["label"], "x": a, "y": b}
                for curve in curves
                for a, b in zip(curve[keys[0]], curve[keys[1]], strict=True)
            ],
            layout={"xaxis": {"title": keys[0].upper()}, "yaxis": {"title": keys[1].upper()}},
        )
    if kind == "confidence":
        if "confidence" not in sample:
            raise ValueError("This experiment did not save prediction confidence.")
        confidence = sample.confidence.dropna().to_numpy(dtype=float)
        count, edges = np.histogram(confidence, bins=20, range=(0, 1))
        return plot(
            [trace("bar", x=(edges[1:] + edges[:-1]) / 2, y=count, width=np.diff(edges))],
            [{"left": a, "right": b, "count": c} for a, b, c in zip(edges, edges[1:], count)],
        )
    if "probabilities" not in sample.columns or sample.probabilities.isna().all():
        raise ValueError(
            "This chart needs stored out-of-fold class probabilities. Rerun the experiment in this version."
        )
    if spec.label >= len(labels):
        raise ValueError("Select an existing class.")
    chosen = labels[spec.label]
    actual = sample.actual.to_numpy() == chosen
    probability = np.asarray(sample.probabilities.to_list())[:, spec.label]
    if kind == "calibration":
        observed, estimated = calibration_curve(actual, probability, n_bins=10, strategy="uniform")
        return plot(
            [line([0, 1], [0, 1], "Perfect calibration", line={"dash": "dot"}), line(estimated, observed, str(chosen))],
            [{"estimated": a, "observed": b} for a, b in zip(estimated, observed, strict=True)],
        )
    if kind == "class_probability":
        classes = []
        for name, mask in (("Actual class", actual), ("Other classes", ~actual)):
            count, edges = np.histogram(probability[mask], bins=20, range=(0, 1))
            classes.append((name, count, edges))
        return plot(
            [
                trace("bar", x=(edge[1:] + edge[:-1]) / 2, y=count, name=name, opacity=0.68)
                for name, count, edge in classes
            ],
            [
                {"group": name, "left": a, "right": b, "count": c}
                for name, count, edge in classes
                for a, b, c in zip(edge, edge[1:], count)
            ],
            layout={"barmode": "overlay"},
        )
    if not actual.any():
        raise ValueError("The selected class is absent in the evaluation samples.")
    thresholds = (
        pd.DataFrame({"probability": probability, "actual": actual})
        .groupby("probability")
        .actual.agg(["sum", "size"])
        .sort_index(ascending=False)
    )
    coverage = thresholds["size"].cumsum().to_numpy() / len(probability)
    gains = thresholds["sum"].cumsum().to_numpy() / actual.sum()
    output = gains if kind == "gains" else gains / coverage
    return plot(
        [line(coverage, output, kind.title()), line([0, 1], [0, 1] if kind == "gains" else [1, 1], "Random baseline")],
        [{"population_fraction": a, kind: b} for a, b in zip(coverage, output, strict=True)],
    )


def regression(run, spec, sample):
    if run["config"]["task"] != "regression" or sample.empty:
        raise ValueError("Select a completed regression experiment with evaluation samples.")
    kind = spec.chart
    sample = sample.assign(residual=sample.actual - sample.predicted)
    if kind in {"residual_feature", "group_error"}:
        if spec.feature not in data.frame_for(run["config"]["version"], columns=[data.ROW, spec.feature]):
            raise ValueError("Select an existing feature.")
        frame = data.frame_for(run["config"]["version"], columns=[data.ROW, spec.feature]).set_index(data.ROW)
        sample[spec.feature] = frame.loc[sample.sample_id, spec.feature].to_numpy()
    if kind == "group_error":
        from .core import capped_categories

        means = sample.groupby(capped_categories(sample[spec.feature]), observed=True).residual.apply(
            lambda x: x.abs().mean()
        )
        return plot(
            [trace("bar", x=means.index.tolist(), y=means.to_numpy())],
            [{"group": group, "mae": mean} for group, mean in means.items()],
        )
    if kind == "residual_distribution":
        count, edges = np.histogram(sample.residual, bins=32)
        return plot(
            [trace("bar", x=(edges[1:] + edges[:-1]) / 2, y=count, width=np.diff(edges))],
            [{"left": a, "right": b, "count": c} for a, b, c in zip(edges, edges[1:], count)],
        )
    if kind == "prediction_error":
        x, y = "actual", "residual"
    elif kind == "residual_feature":
        x, y = spec.feature, "residual"
    elif kind == "actual_predicted":
        x, y = "actual", "predicted"
    else:
        x, y = "predicted", "residual"
    shown = sampled(sample)
    values = [points(shown[x].to_numpy(), shown[y].to_numpy(), customdata=shown.sample_id.to_numpy())]
    if kind == "actual_predicted":
        extremes = [sample.actual.min(), sample.actual.max()]
        values.append(line(extremes, extremes, "Perfect prediction", line={"dash": "dot"}))
    info = (
        {"shown": len(shown), "total": len(sample), "method": "Deterministic display sample"}
        if len(shown) < len(sample)
        else None
    )
    return plot(values, sample, sample=info, layout={"xaxis": {"title": x}, "yaxis": {"title": y}})


def cluster_chart(run, spec):
    records = pd.DataFrame(run.get("embedding", []))
    if records.empty:
        raise ValueError("A fitted clustering experiment with embedding data is required.")
    kind = spec.chart
    if spec.group:
        picked = records.cluster.astype(str).eq(spec.group)
        if not picked.any():
            raise ValueError("The requested cluster is absent.")
        display = records.loc[picked]
    else:
        display = records
    if kind == "cluster_sizes":
        counts = display.cluster.value_counts(sort=False).sort_index()
        return plot(
            [trace("bar", x=counts.index.astype(str).tolist(), y=counts.to_numpy())],
            [{"cluster": label, "size": size} for label, size in counts.items()],
        )
    if kind == "explained_variance" or kind == "feature_contribution":
        variance = run.get("explained_variance", [])
        if not variance:
            raise ValueError("This chart requires a PCA clustering experiment.")
        if kind == "explained_variance":
            return plot(
                [trace("bar", x=[f"PC {i + 1}" for i in range(len(variance))], y=variance)],
                [{"component": i + 1, "explained_variance": value} for i, value in enumerate(variance)],
            )
        components = np.asarray(run["components"])
        names = services.trusted_pipeline(run["id"])[:-1].get_feature_names_out().tolist()
        magnitude = np.sqrt(np.square(components).sum(axis=0))
        indexes = np.argsort(magnitude)[-20:]
        return plot(
            [trace("bar", x=magnitude[indexes], y=[names[i] for i in indexes], orientation="h")],
            [{"feature": key, "loading_magnitude": value} for key, value in zip(names, magnitude, strict=True)],
            notes=["Magnitude combines the saved component loadings in transformed feature space."],
        )
    if kind.startswith("silhouette"):
        subset = sampled(records[records.cluster >= 0], 2000)
        tags = subset.cluster.to_numpy()
        if not 1 < len(np.unique(tags)) < len(tags):
            raise ValueError(
                "Silhouette requires at least two non-noise clusters and fewer clusters than observations."
            )
        schema = run["feature_schema"]
        frame = data.frame_for(run["config"]["version"], columns=[data.ROW, *schema]).set_index(data.ROW)
        x = ml.inputs(frame.loc[subset.sample_id], schema)
        transformed = services.trusted_pipeline(run["id"])[:-1].transform(x)
        scores = metrics.silhouette_samples(transformed, tags)
        subset = subset.assign(silhouette=scores)
        if spec.group:
            subset = subset.loc[subset.cluster.astype(str).eq(spec.group)]
        traces = []
        for label, part in subset.groupby("cluster"):
            if kind == "silhouette_distribution":
                h, edges = np.histogram(part.silhouette, bins=20, range=(-1.0, 1.0))
                traces.append(trace("bar", x=(edges[1:] + edges[:-1]) / 2, y=h, name=str(label), opacity=0.65))
            else:
                ordered = part.sort_values("silhouette")
                traces.append(
                    trace(
                        "bar",
                        x=ordered.silhouette.to_numpy(),
                        y=[f"{label} · {i}" for i in range(len(part))],
                        width=1,
                        name=f"Cluster {label}",
                        orientation="h",
                        customdata=ordered.sample_id.to_numpy(),
                        meta="source-rows",
                    )
                )
        return plot(
            traces,
            subset.drop(columns="coordinates"),
            layout={"barmode": "overlay"},
            notes=["Silhouette is computed on at most 2,000 non-noise points in fitted feature space."],
        )
    if kind.endswith("_projection") and not kind.startswith(run["config"]["reduction"]):
        raise ValueError("Choose an experiment with the matching dimensionality reduction method.")
    coord = np.asarray(display.coordinates.to_list())
    keys = [f"component_{i + 1}" for i in range(coord.shape[1])]
    values = display.drop(columns="coordinates").assign(**{key: coord[:, i] for i, key in enumerate(keys)})
    if kind in {"cluster_centroids", "cluster_distances"}:
        centers = values.groupby("cluster")[keys].mean()
        rows = centers.reset_index()
        if kind == "cluster_distances":
            from scipy.spatial.distance import cdist

            distances = cdist(centers, centers)
            names = centers.index.astype(str).tolist()
            return plot(
                [heat(names, names, distances, colorscale="Viridis")],
                pd.DataFrame(distances, columns=names, index=names).rename_axis("cluster").reset_index(),
                notes=["Distances are between displayed embedding centroids."],
            )
        return plot(
            [
                points(
                    centers[keys[0]].to_numpy(),
                    centers[keys[1]].to_numpy(),
                    text=centers.index.astype(str).tolist(),
                    marker={"size": 14, "symbol": "diamond"},
                )
            ],
            rows,
            notes=["Centroids are means of the saved projected coordinates."],
        )
    shown = sampled(values)
    traces = []
    for label, group in shown.groupby("cluster"):
        tag = "Noise" if label == -1 else f"Cluster {label}"
        a, b = (group[key].to_numpy() for key in keys[:2])
        if len(keys) == 3:
            traces.append(
                trace(
                    "scatter3d",
                    x=a,
                    y=b,
                    z=group[keys[2]].to_numpy(),
                    mode="markers",
                    name=tag,
                    marker={"size": 3},
                    customdata=group.sample_id.to_numpy(),
                    meta="source-rows",
                )
            )
        else:
            traces.append(points(a, b, tag, customdata=group.sample_id.to_numpy()))
    return plot(
        traces,
        values,
        sample={"shown": len(shown), "total": len(values), "method": "Deterministic display sample"}
        if len(shown) < len(values)
        else None,
    )


def compare_chart(run, spec):
    additional = [
        services.completed(identifier, details=False)
        for identifier in dict.fromkeys(spec.comparisons)
        if identifier != run["id"]
    ]
    if not additional and run.get("baseline"):
        additional = [services.completed(run["baseline"], details=False)]
        if spec.chart in {
            "baseline_variant",
            "metric_delta",
            "feature_removal",
            "feature_addition",
            "preprocessing_comparison",
            "hyperparameter_impact",
        }:
            run, additional = additional[0], [run]
    all_runs = [run, *additional]
    metric = spec.metric or next(
        (key for key in ("accuracy", "rmse", "silhouette") if key in run["metrics"]), next(iter(run["metrics"]))
    )
    kind = spec.chart
    if kind != "training_time":
        for item in additional:
            keys = ("version", "task", "target", "validation")
            if run["split_fingerprint"] != item["split_fingerprint"] or any(
                run["config"][key] != item["config"][key] for key in keys
            ):
                raise ValueError("Compare experiments with the same dataset, target and evaluation split.")
    rows = [
        {
            "name": candidate["name"],
            "metric": candidate["metrics"].get(metric),
            "seconds": candidate["duration"],
            "features": len(candidate["config"]["features"]),
            "factor": candidate.get("factor"),
        }
        for candidate in all_runs
    ]
    if kind in {"cv_box", "cv_violin"}:
        rows = [
            {"experiment": candidate["name"], "fold": i + 1, metric: fold[metric]}
            for candidate in all_runs
            for i, fold in enumerate(candidate["folds"])
            if fold.get(metric) is not None
        ]
        if not rows:
            raise ValueError("The selected metric has no saved fold results.")
        return plot(
            [
                trace("box" if kind == "cv_box" else "violin", name=name, y=sub[metric].to_numpy())
                for name, sub in pd.DataFrame(rows).groupby("experiment", sort=False)
            ],
            rows,
        )
    if kind == "hyperparameter_sensitivity":
        if not spec.parameter:
            raise ValueError("Enter a hyperparameter present in compatible runs.")
        points_ = [
            {
                "run": item["name"],
                "value": item["config"]["params"][spec.parameter],
                "metric": item["metrics"].get(metric),
            }
            for item in all_runs
            if spec.parameter in item["config"]["params"]
        ]
        return plot(
            [
                points(
                    [row["value"] for row in points_],
                    [row["metric"] for row in points_],
                    text=[row["run"] for row in points_],
                )
            ],
            points_,
        )
    if kind == "performance_complexity":
        return plot(
            [
                points(
                    [row["features"] for row in rows],
                    [row["metric"] for row in rows],
                    text=[row["name"] for row in rows],
                    marker={"size": [5 + min(row["seconds"], 25) for row in rows]},
                )
            ],
            rows,
            layout={"xaxis": {"title": "Input features"}, "yaxis": {"title": metric}},
        )
    if kind in {
        "metric_delta",
        "feature_removal",
        "feature_addition",
        "preprocessing_comparison",
        "hyperparameter_impact",
    }:
        mappings = {"feature_removal": "features", "feature_addition": "features", "hyperparameter_impact": "parameter"}
        filtered = []
        for candidate, row in zip(additional, rows[1:], strict=True):
            metadata = candidate.get("factor") or {}
            factor = metadata.get("name")
            if kind in mappings and factor != mappings[kind]:
                continue
            if kind in {"feature_removal", "feature_addition"}:
                before, after = metadata.get("before"), metadata.get("after")
                if (
                    not isinstance(before, list)
                    or not isinstance(after, list)
                    or ((len(after) < len(before)) != (kind == "feature_removal"))
                ):
                    continue
            if kind == "preprocessing_comparison" and factor not in {
                "imputer",
                "scaler",
                "encoder",
                "selection",
                "polynomial",
            }:
                continue
            if row["metric"] is not None and rows[0]["metric"] is not None:
                filtered.append({**row, "delta": row["metric"] - rows[0]["metric"]})
        return plot(
            [trace("bar", x=[row["name"] for row in filtered], y=[row["delta"] for row in filtered])],
            filtered,
            notes=[f"Delta = variant minus baseline ({run['name']})."],
        )
    key = "seconds" if kind == "training_time" else "metric"
    if kind == "model_ranking":
        rows = sorted(
            (row for row in rows if row["metric"] is not None),
            key=lambda row: row["metric"],
            reverse=metric not in ml.MINIMIZE,
        )
    return plot(
        [trace("bar", x=[row["name"] for row in rows], y=[row[key] for row in rows])],
        rows,
        layout={"yaxis": {"title": "Training seconds" if key == "seconds" else metric}},
    )


def explain_chart(run, spec):
    job = store.get("job", spec.explanation)
    if job["kind"] != "explain" or job["status"] != "completed" or job["payload"]["experiment"] != run["id"]:
        raise ValueError("Choose a completed SHAP job from this experiment.")
    report = job["result"]
    kind = spec.chart
    if kind in {"permutation_importance", "shap_summary"}:
        values = report["permutation"] if kind == "permutation_importance" else report["importance"]
        rows = [
            {"feature": feature, "value": score} for feature, score in sorted(values.items(), key=lambda item: item[1])
        ]
        return plot(
            [trace("bar", x=[row["value"] for row in rows], y=[row["feature"] for row in rows], orientation="h")], rows
        )
    features = report["features"]
    selected = spec.feature if spec.feature in features else features[0]
    values = np.asarray(report["values"], dtype=float)
    feature_data = np.asarray(report["feature_values"], dtype=float)
    if values.ndim == 3:
        if spec.label >= values.shape[2]:
            raise ValueError("Select a class from the explanation.")
        values = values[:, :, spec.label]
    ids = report["sample_ids"]
    if kind == "shap_dependence":
        index = features.index(selected)
        return plot(
            [points(feature_data[:, index], values[:, index], customdata=ids)],
            [
                {"sample_id": key, "feature_value": x, "shap": y}
                for key, x, y in zip(ids, feature_data[:, index], values[:, index], strict=True)
            ],
        )
    if kind == "shap_waterfall":
        order = np.argsort(np.abs(values[0]))[-15:]
        contributions = values[0, order]
        base = report["base_values"][0]
        base = base[spec.label] if isinstance(base, list) else base
        omitted = float(values[0].sum() - contributions.sum())
        labels = ["Base", *[features[i] for i in order], "Other features", "Output"]
        heights = [base, *contributions, omitted, 0]
        return plot(
            [trace("waterfall", x=labels, y=heights, measure=["absolute", *["relative"] * (len(order) + 1), "total"])],
            [{"feature": label, "contribution": y} for label, y in zip(labels, heights, strict=True)],
            notes=[f"Explanation for source row {ids[0]}."],
        )
    order = np.argsort(np.abs(values).mean(axis=0))[-15:]
    traces, rows = [], []
    for index in order:
        traces.append(
            points(
                values[:, index],
                [features[index]] * len(ids),
                features[index],
                customdata=ids,
                marker={"color": feature_data[:, index], "colorscale": "RdBu", "size": 6},
            )
        )
        rows.extend(
            {"feature": features[index], "sample_id": key, "shap": score, "feature_value": val}
            for key, score, val in zip(ids, values[:, index], feature_data[:, index], strict=True)
        )
    return plot(traces, rows, notes=["Point colors scale independently within each displayed transformed feature."])


def existing_model(run, spec, progress):
    config = run["config"]
    schema = run["feature_schema"]
    frame = data.frame_for(config["version"], columns=[data.ROW, *schema]).set_index(data.ROW)
    x = ml.inputs(frame, schema)
    train_ids = run.get("fit_sample_ids") or x.index.tolist()
    train = sampled(x.loc[train_ids], 120)
    pipeline = services.trusted_pipeline(run["id"])
    labels = run.get("labels", [])
    if labels and spec.label >= len(labels):
        raise ValueError("Select an existing class.")
    if spec.chart == "decision_boundary":
        names = list(schema)
        if len(names) != 2 or any(schema[key]["kind"] != "number" for key in names) or not labels:
            raise ValueError("Decision boundaries require a classifier trained on exactly two numerical features.")
        grid = [np.linspace(x[key].quantile(0.02), x[key].quantile(0.98), 72) for key in names]
        a, b = np.meshgrid(*grid)
        dense = pd.DataFrame({names[0]: a.ravel(), names[1]: b.ravel()})
        score = pipeline.predict(dense).reshape(a.shape)
        return plot(
            [heat(*grid, score, colorscale="Viridis")],
            dense.assign(class_index=score.ravel()),
            layout={"xaxis": {"title": names[0]}, "yaxis": {"title": names[1]}},
            notes=[
                "Surface uses predicted classes from the stored fitted pipeline. Class indices follow the experiment label order."
            ],
        )
    feat = spec.feature
    if feat not in schema or schema[feat]["kind"] != "number":
        raise ValueError("Select a numerical input to the fitted model.")
    observed = train[feat].dropna()
    if observed.nunique() < 2:
        raise ValueError("Partial dependence needs a varying value in the selected training feature.")
    grid = np.unique(observed.quantile(np.linspace(0.02, 0.98, 25)).to_numpy())
    values = []
    for i, value in enumerate(grid):
        progress("Predicting on feature grid", i, len(grid))
        replaced = train.assign(**{feat: value})
        estimates = pipeline.predict_proba(replaced)[:, spec.label] if labels else pipeline.predict(replaced)
        values.append(estimates)
    matrix = np.vstack(values)
    if spec.chart == "ice":
        return plot(
            [line(grid, matrix[:, i], str(row), opacity=0.48) for i, row in enumerate(train.index[:24])],
            [
                {"sample_id": row, "value": value, "prediction": matrix[i, j]}
                for i, value in enumerate(grid)
                for j, row in enumerate(train.index[:24])
            ],
        )
    return plot(
        [line(grid, matrix.mean(axis=1), "Mean prediction")],
        [{"value": value, "prediction": estimate} for value, estimate in zip(grid, matrix.mean(axis=1), strict=True)],
        notes=["Predictions are averaged over up to 120 rows from the fitted training partition."],
    )


def refit_curves(run, spec, progress):
    from sklearn.model_selection import train_test_split

    config = run["config"]
    source = services.training_frame(config)
    frame, x, y, labels, schema = ml.setup(source, config)
    if len(x) > 5000 or config["validation"] == "time":
        raise ValueError(
            "Refit curves currently support datasets with up to 5,000 eligible rows and non-temporal validation."
        )
    rounds = [0.35, 0.6, 0.8, 1.0] if spec.chart == "learning_curve" else spec.values
    if not rounds or spec.chart == "validation_curve" and not spec.parameter:
        raise ValueError("Provide a model hyperparameter and trial values.")
    splits = ml.partitions(frame, y, config)
    evaluate = metrics.accuracy_score if labels else metrics.root_mean_squared_error
    rows = []
    for i, amount in enumerate(rounds):
        progress("Refitting within recorded splits", i, len(rounds))
        for fold, (train, valid) in enumerate(splits, 1):
            if spec.chart == "learning_curve":
                candidate = config
                if amount < 1:
                    train, _ = train_test_split(
                        train, train_size=amount, random_state=config["seed"], stratify=y[train] if labels else None
                    )
            else:
                value = int(amount) if float(amount).is_integer() else amount
                candidate = {**config, "params": {**config["params"], spec.parameter: value}}
            pipe = clone(ml.build_pipeline(candidate, schema))
            pipe.fit(x.iloc[train], y[train])
            rows.append(
                {
                    "step": amount,
                    "fold": fold,
                    "n_train": len(train),
                    "train": evaluate(y[train], pipe.predict(x.iloc[train])),
                    "validation": evaluate(y[valid], pipe.predict(x.iloc[valid])),
                }
            )
    matrix = pd.DataFrame(rows).groupby("step")[["train", "validation"]].mean()
    return plot(
        [line(matrix.index.tolist(), matrix[key].to_numpy(), key.title()) for key in matrix],
        rows,
        notes=[
            "Every fit reuses the experiment's validation specification and fits preprocessing inside the training split.",
            "Scores are accuracy for classification and RMSE for regression.",
        ],
    )


def build_model_chart(spec, progress=lambda *_: None, *, export=False):
    run = services.completed(spec.run)
    allowed = {item["id"] for item in catalog_for(run)["charts"]}
    if spec.chart not in allowed:
        raise ValueError("Choose an analysis compatible with this experiment.")
    sample = pd.DataFrame(run.get("samples", []))
    if spec.chart in {"partial_dependence", "ice", "decision_boundary"}:
        result = existing_model(run, spec, progress)
    elif spec.chart in CLASSIFICATION:
        result = classification(run, spec, sample)
    elif spec.chart in REGRESSION:
        result = regression(run, spec, sample)
    elif spec.chart in CLUSTER:
        result = cluster_chart(run, spec)
    elif spec.chart in EXPLANATION:
        result = explain_chart(run, spec)
    elif spec.chart in {"learning_curve", "validation_curve"}:
        result = refit_curves(run, spec, progress)
    else:
        result = compare_chart(run, spec)
    if not result["data"] or len(result["data_rows"]) == 0:
        raise ValueError("No saved evaluation values match this selection.")
    result.update(
        title=spec.chart.replace("_", " ").title(),
        version=run["config"]["version"],
        filtered_rows=len(sample) or len(run.get("embedding", [])),
        chart_records=len(result["data_rows"]),
    )
    if not export:
        result.pop("data_rows")
    return normalize(result)


def model_chart_job(payload, progress):
    return build_model_chart(ModelChart.model_validate(payload), progress)
