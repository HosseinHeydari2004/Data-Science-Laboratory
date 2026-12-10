"""Tabular estimators, fold-local preprocessing and reproducible evaluation."""

import hashlib
import importlib
import json
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.base import clone
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.manifold import TSNE
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor

from .data import ROW, clean

CLASSIFIERS = {
    "Logistic Regression": LogisticRegression,
    "Random Forest Classifier": RandomForestClassifier,
    "Decision Tree Classifier": DecisionTreeClassifier,
    "KNN Classifier": KNeighborsClassifier,
    "Support Vector Classifier": SVC,
    "Gaussian Naive Bayes": GaussianNB,
    "AdaBoost Classifier": AdaBoostClassifier,
    "Extra Trees Classifier": ExtraTreesClassifier,
    "Extra Tree Classifier": ExtraTreeClassifier,
    "Gradient Boosting Classifier": GradientBoostingClassifier,
    "XGBoost Classifier": "xgboost.XGBClassifier",
    "LightGBM Classifier": "lightgbm.LGBMClassifier",
    "MLP Classifier": MLPClassifier,
}
REGRESSORS = {
    "Linear Regression": LinearRegression,
    "Ridge": Ridge,
    "Lasso": Lasso,
    "ElasticNet": ElasticNet,
    "Random Forest Regressor": RandomForestRegressor,
    "Decision Tree Regressor": DecisionTreeRegressor,
    "KNN Regressor": KNeighborsRegressor,
    "Support Vector Regressor": SVR,
    "Gradient Boosting Regressor": GradientBoostingRegressor,
    "AdaBoost Regressor": AdaBoostRegressor,
    "Extra Trees Regressor": ExtraTreesRegressor,
    "Extra Tree Regressor": ExtraTreeRegressor,
    "XGBoost Regressor": "xgboost.XGBRegressor",
    "LightGBM Regressor": "lightgbm.LGBMRegressor",
    "MLP Regressor": MLPRegressor,
}
CLUSTERERS = {
    "K-Means": KMeans,
    "DBSCAN": DBSCAN,
    "Agglomerative": AgglomerativeClustering,
    "Gaussian Mixture": GaussianMixture,
}
GROUPS = {"binary": CLASSIFIERS, "multiclass": CLASSIFIERS, "regression": REGRESSORS, "clustering": CLUSTERERS}
PARAMETERS = {
    "n_estimators": (10, 300, "Number of boosting rounds or trees."),
    "max_depth": (1, 32, "Maximum depth of each tree."),
    "n_neighbors": (1, 50, "Neighbors used to make each prediction."),
    "n_clusters": (2, 20, "Number of clusters to discover."),
    "n_components": (2, 20, "Number of mixture components."),
    "min_samples": (2, 100, "Minimum samples in a dense neighborhood."),
    "eps": (0.001, 50.0, "Maximum distance between neighboring points."),
    "C": (0.0001, 100.0, "Inverse regularization strength."),
    "alpha": (0.00001, 100.0, "Regularization or smoothing strength."),
    "var_smoothing": (1e-12, 0.01, "Variance smoothing for Gaussian probabilities."),
    "learning_rate": (0.001, 2.0, "Contribution of each boosting step."),
    "min_samples_leaf": (1, 100, "Minimum samples in a leaf."),
    "l1_ratio": (0.0, 1.0, "Share of L1 regularization."),
    "max_iter": (20, 2000, "Maximum optimization iterations."),
    "kernel": (("linear", "poly", "rbf", "sigmoid"), None, "Kernel used to compute similarities."),
    "weights": (("uniform", "distance"), None, "How neighboring samples are weighted."),
    "activation": (("identity", "logistic", "tanh", "relu"), None, "Hidden-layer activation function."),
}
OVERRIDES = {
    "XGBoost": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1},
    "LightGBM": {"max_depth": 8},
}
PREPROCESSING = {
    "imputer": ["mean", "median", "most_frequent", "constant", "knn"],
    "scaler": ["none", "standard", "minmax", "robust", "maxabs", "normalize"],
    "encoder": ["onehot", "ordinal", "target"],
    "selection": ["none", "variance"],
    "polynomial": ["none", "quadratic"],
    "categorical_imputer": ["most_frequent", "constant"],
}
DEFAULTS = dict(
    imputer="median",
    scaler="standard",
    encoder="onehot",
    selection="none",
    polynomial="none",
    categorical_imputer="most_frequent",
)
MINIMIZE = {"mae", "mse", "rmse", "median_ae", "mape", "log_loss", "davies_bouldin", "inertia"}


def model_class(task, name):
    factory = GROUPS[task].get(name)
    if isinstance(factory, str):
        module, symbol = factory.split(".")
        return getattr(importlib.import_module(module), symbol)
    if factory is None:
        raise ValueError(f"{name} cannot be used for {task}")
    return factory


def parameter_schema(task, algorithm):
    model = model_class(task, algorithm)()
    defaults = {**model.get_params(), **OVERRIDES.get(algorithm.split()[0], {})}
    schema = {}
    for key, (low, high, description) in PARAMETERS.items():
        default = defaults.get(key)
        if key not in defaults and not algorithm.startswith("XGBoost"):
            continue
        if key not in defaults:
            continue
        if isinstance(low, tuple):
            schema[key] = {"type": "choice", "choices": list(low), "default": default, "description": description}
        else:
            schema[key] = {
                "type": "integer" if isinstance(low, int) else "number",
                "min": low,
                "max": high,
                "default": default,
                "description": description,
            }
    return schema


def parameters(config):
    schema = parameter_schema(config["task"], config["algorithm"])
    params = {}
    for key, value in config["params"].items():
        rule = schema.get(key)
        if rule is None:
            raise ValueError(f"Unknown parameter: {key}")
        if rule["type"] == "choice":
            if value not in rule["choices"]:
                raise ValueError(f"Unsupported option for {key}")
        elif value is None and rule["default"] is None:
            pass
        elif (
            type(value) not in {int, float}
            or not rule["min"] <= value <= rule["max"]
            or (rule["type"] == "integer" and type(value) is not int)
        ):
            raise ValueError(f"{key} must be a {rule['type']} between {rule['min']} and {rule['max']}")
        params[key] = value
    return params


def make_model(config, *, device="cpu", model_threads=1):
    model = model_class(config["task"], config["algorithm"])()
    available = model.get_params()
    defaults = {
        key: value
        for key, value in {
            "random_state": config["seed"],
            "n_jobs": model_threads,
            "probability": True,
            "verbosity": -1,
            **OVERRIDES.get(config["algorithm"].split()[0], {}),
        }.items()
        if key in available
    }
    if config["algorithm"].startswith("XGBoost"):
        defaults.update(verbosity=0, device="cuda" if device == "gpu" else "cpu")
    if device == "gpu" and config["algorithm"].startswith("LightGBM"):
        defaults["device_type"] = "cuda"
    if config["algorithm"] == "Logistic Regression":
        defaults.pop("n_jobs", None)
    return model.set_params(**{**defaults, **parameters(config)})


def options(config):
    result = {**DEFAULTS, **config["preprocessing"]}
    for key, value in result.items():
        if value not in PREPROCESSING.get(key, []):
            raise ValueError(f"Unsupported preprocessing choice: {key} = {value}")
    if result["encoder"] == "target" and (config["task"] == "clustering" or config["validation"] in {"group", "time"}):
        raise ValueError("Target encoding is disabled for clustering, grouped and temporal splits")
    return result


def feature_schema(frame, config):
    schema = {}
    for name in config["features"]:
        column = frame[name]
        if pd.api.types.is_bool_dtype(column):
            kind = "boolean"
        elif pd.api.types.is_datetime64_any_dtype(column):
            kind = "datetime"
        elif name not in config["categorical"] and pd.api.types.is_numeric_dtype(column):
            kind = "number"
        else:
            kind = "category"
        schema[name] = {
            "kind": kind,
            "options": clean(column.dropna().astype(str).value_counts().head(30).index.tolist())
            if kind == "category"
            else [],
        }
    return schema


def inputs(frame, schema):
    missing = list(set(schema) - set(frame))
    if missing:
        raise ValueError(f"Missing features: {', '.join(sorted(missing))}")
    frame = frame[list(schema)].copy()
    for name, spec in schema.items():
        if spec["kind"] == "number":
            frame[name] = pd.to_numeric(frame[name], errors="raise").astype(float)
            if np.isinf(frame[name]).any():
                raise ValueError(f"{name} contains infinite values")
        elif spec["kind"] == "datetime":
            dates = pd.to_datetime(frame[name], errors="raise", utc=True)
            frame[name] = dates.map(lambda date: date.timestamp() if pd.notna(date) else np.nan).astype(float)
        elif spec["kind"] == "boolean":
            flags = frame[name].map(lambda value: str(value).lower() if pd.notna(value) else None)
            if not flags.dropna().isin(["true", "false", "0", "1", "0.0", "1.0"]).all():
                raise ValueError(f"{name} must contain Boolean values")
            frame[name] = flags.map({"true": 1.0, "false": 0.0, "0": 0.0, "1": 1.0, "0.0": 0.0, "1.0": 1.0})
        else:
            frame[name] = frame[name].map(lambda value: str(value) if pd.notna(value) else np.nan).astype(object)
    return frame


def build_pipeline(config, schema, *, device="cpu", model_threads=1):
    settings = options(config)
    scalers = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
        "maxabs": MaxAbsScaler,
        "normalize": Normalizer,
    }
    numeric = [name for name, spec in schema.items() if spec["kind"] != "category"]
    categorical = [name for name, spec in schema.items() if spec["kind"] == "category"]
    if settings["polynomial"] == "quadratic" and len(numeric) > 24:
        raise ValueError("Quadratic features are limited to 24 numerical inputs")
    strategy = settings["imputer"]
    imputer = (
        KNNImputer(keep_empty_features=True)
        if strategy == "knn"
        else SimpleImputer(
            strategy=strategy, fill_value=0 if strategy == "constant" else None, keep_empty_features=True
        )
    )
    number_steps = [("imputer", imputer)]
    if settings["scaler"] != "none":
        number_steps.append(("scaler", scalers[settings["scaler"]]()))
    if settings["polynomial"] == "quadratic":
        number_steps.append(("polynomial", PolynomialFeatures(include_bias=False)))
    sparse_onehot = config["algorithm"] in {
        "Logistic Regression",
        "Random Forest Classifier",
        "Random Forest Regressor",
    }
    encoders = {
        "onehot": OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20, sparse_output=sparse_onehot),
        "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        "target": TargetEncoder(
            target_type={"binary": "binary", "multiclass": "multiclass", "regression": "continuous"}.get(
                config["task"], "auto"
            ),
            cv=3,
            random_state=config["seed"],
        ),
    }
    categorical_steps = [
        (
            "imputer",
            SimpleImputer(strategy=settings["categorical_imputer"], fill_value="(missing)", keep_empty_features=True),
        ),
        ("encoder", encoders[settings["encoder"]]),
    ]
    transform = ColumnTransformer(
        [("num", Pipeline(number_steps), numeric), ("cat", Pipeline(categorical_steps), categorical)]
    )
    return Pipeline(
        [
            ("preprocessing", transform),
            ("selection", VarianceThreshold() if settings["selection"] == "variance" else "passthrough"),
            ("model", make_model(config, device=device, model_threads=model_threads)),
        ]
    )


def partitions(frame, y, config):
    method, seed = config["validation"], config["seed"]
    pos = np.arange(len(frame))
    folds = config["folds"]
    if method in {"holdout", "stratified"}:
        train, test = train_test_split(
            pos, test_size=config["test_size"], random_state=seed, stratify=y if method == "stratified" else None
        )
        return [(train, test)]
    if method == "group":
        groups = frame[config["group"]]
        if groups.isna().any():
            raise ValueError("Group values cannot be missing")
        return list(GroupKFold(n_splits=folds).split(pos, y, groups))
    if method == "time":
        dates = pd.to_datetime(frame[config["time"]], errors="raise", utc=True)
        if dates.isna().any():
            raise ValueError("Time values cannot be missing")
        unique = np.sort(dates.unique().asi8)
        return [
            (
                pos[dates.isin(pd.to_datetime(unique[train], utc=True))],
                pos[dates.isin(pd.to_datetime(unique[test], utc=True))],
            )
            for train, test in TimeSeriesSplit(n_splits=folds).split(unique)
        ]
    splitter = (
        StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        if method == "stratified_kfold"
        else KFold(n_splits=folds, shuffle=True, random_state=seed)
    )
    return list(splitter.split(pos, y))


def setup(frame, config):
    features = config["features"]
    if len(set(features)) != len(features) or ROW in features or not set(features) <= set(frame):
        raise ValueError("Select distinct existing features")
    if not set(config["categorical"]) <= set(features):
        raise ValueError("Categorical overrides must be selected features")
    target = config["target"]
    for column in (target, config["group"], config["time"]):
        if column is not None and (column == ROW or column not in frame or column in features):
            raise ValueError("Target, group and time columns must exist and be excluded from input features")
    if config["task"] != "clustering" and not target:
        raise ValueError("Select a target column")
    if config["validation"] == "group" and not config["group"] or config["validation"] == "time" and not config["time"]:
        raise ValueError("Select the column required by the validation strategy")
    if config["task"] == "regression" and config["validation"] in {"stratified", "stratified_kfold"}:
        raise ValueError("Stratification requires classification")
    if target:
        eligible = frame[target].notna()
        if not eligible.all():
            frame = frame.loc[eligible]
    if len(frame) < 8:
        raise ValueError("At least eight eligible samples are required")
    if len(frame) > 30000:
        raise ValueError("Experiments are limited to 30,000 rows")
    schema = feature_schema(frame, config)
    x = inputs(frame, schema)
    for name in x:
        if schema[name]["kind"] == "category" and x[name].nunique() > 2000:
            raise ValueError(f"{name} exceeds 2,000 categories. Exclude identifiers before training.")
    y, labels = None, []
    if config["task"] in {"binary", "multiclass"}:
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(frame[target])
        labels = clean(label_encoder.classes_)
        if (
            config["task"] == "binary"
            and len(labels) != 2
            or config["task"] == "multiclass"
            and not 3 <= len(labels) <= 30
        ):
            raise ValueError("Binary classification requires two classes and multiclass requires 3–30 classes")
    elif config["task"] == "regression":
        y = pd.to_numeric(frame[target], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("Regression targets must be finite")
    return frame, x, y, labels, schema


def evaluate(y, prediction, labels, probability, *, plots=True):
    if not labels:
        nonzero = np.abs(y) > np.finfo(float).eps
        return clean(
            {
                "mae": metrics.mean_absolute_error(y, prediction),
                "mse": metrics.mean_squared_error(y, prediction),
                "rmse": metrics.root_mean_squared_error(y, prediction),
                "r2": metrics.r2_score(y, prediction) if len(y) > 1 else None,
                "median_ae": metrics.median_absolute_error(y, prediction),
                "mape": metrics.mean_absolute_percentage_error(y[nonzero], prediction[nonzero])
                if nonzero.any()
                else None,
                "explained_variance": metrics.explained_variance_score(y, prediction),
            }
        ), {}
    indices = np.arange(len(labels))
    values = {
        "accuracy": metrics.accuracy_score(y, prediction),
        "balanced_accuracy": metrics.balanced_accuracy_score(y, prediction),
        "mcc": metrics.matthews_corrcoef(y, prediction),
    }
    for avg in ("macro", "micro", "weighted"):
        for key, scorer in (
            ("precision", metrics.precision_score),
            ("recall", metrics.recall_score),
            ("f1", metrics.f1_score),
        ):
            values[f"{key}_{avg}"] = scorer(y, prediction, labels=indices, average=avg, zero_division=0)
    details = {}
    if plots:
        details = {
            "confusion": metrics.confusion_matrix(y, prediction, labels=indices),
            "report": metrics.classification_report(
                y, prediction, labels=indices, target_names=list(map(str, labels)), output_dict=True, zero_division=0
            ),
            "classes": labels,
        }
    if probability is not None:
        values["log_loss"] = metrics.log_loss(y, probability, labels=indices)
        curves, scores, weights = [], [], []
        for i, label in enumerate(labels):
            binary = y == i
            if len(np.unique(binary)) < 2:
                continue
            scores.append(metrics.roc_auc_score(binary, probability[:, i]))
            weights.append(int(binary.sum()))
            if plots:
                fpr, tpr, _ = metrics.roc_curve(binary, probability[:, i])
                precision, recall, _ = metrics.precision_recall_curve(binary, probability[:, i])
                curves.append({"label": label, "fpr": fpr, "tpr": tpr, "precision": precision, "recall": recall})
        if scores:
            values.update(roc_auc_ovr_macro=np.mean(scores), roc_auc_ovr_weighted=np.average(scores, weights=weights))
        if len(np.unique(y)) == len(labels) and len(labels) > 2:
            values["roc_auc_ovo"] = metrics.roc_auc_score(y, probability, multi_class="ovo")
        selected = range(len(labels)) if len(labels) > 2 else [1]
        ap = [metrics.average_precision_score(y == i, probability[:, i]) for i in selected if (y == i).any()]
        if ap:
            values["average_precision"] = np.mean(ap)
        if plots:
            details["curves"] = curves
    return clean(values), clean(details)


def probabilities(model, frame, labels):
    if not labels or not hasattr(model, "predict_proba"):
        return None
    result = np.zeros((frame.shape[0], len(labels)))
    result[:, model.classes_.astype(int)] = model.predict_proba(frame)
    sums = result.sum(axis=1, keepdims=True)
    if not np.isfinite(result).all() or (result < 0).any() or (sums <= 0).any():
        raise ValueError("The estimator produced invalid class probabilities")
    return result / sums


def fingerprint(samples):
    return hashlib.sha256(json.dumps(clean(samples), separators=(",", ":")).encode()).hexdigest()


def dependencies():
    return {
        package: version(package)
        for package in (
            "scikit-learn",
            "numpy",
            "pandas",
            "joblib",
            "xgboost",
            "lightgbm",
            "scipy",
            "umap-learn",
            "pyarrow",
        )
    }


def train(frame, config, progress, *, fit_final=True, predictions=True, prepared=None, device="cpu", model_threads=1):
    started = time.monotonic()
    frame, x, y, labels, schema = prepared if prepared is not None else setup(frame, config)
    model = build_pipeline(config, schema, device=device, model_threads=model_threads)
    if config["task"] == "clustering":
        return cluster(frame, x, model, config, schema, progress, started)
    splits = partitions(frame, y, config)
    ids = frame[ROW].to_numpy()
    fold_scores, sample_parts = [], []
    repeated = False
    hashes = pd.util.hash_pandas_object(x, index=False).to_numpy() if predictions else None
    for fold, (train_index, test_index) in enumerate(splits):
        progress(f"Fitting fold {fold + 1} of {len(splits)}", fold, len(splits) + int(fit_final))
        candidate = clone(model)
        if labels and len(np.unique(y[train_index])) != len(labels):
            raise ValueError(f"Training fold {fold + 1} omits a class. Use more samples or stratification.")
        candidate.fit(x.iloc[train_index], y[train_index])
        test = candidate[:-1].transform(x.iloc[test_index])
        estimator = candidate[-1]
        predicted = estimator.predict(test)
        probability = probabilities(estimator, test, labels)
        fold_scores.append(evaluate(y[test_index], predicted, labels, probability, plots=False)[0])
        if predictions:
            sample_parts.append((test_index, predicted, probability, fold))
            if not repeated:
                repeated = bool(np.intersect1d(hashes[train_index], hashes[test_index]).size)
    aggregate = {}
    for key in {key for fold in fold_scores for key in fold}:
        vals = [fold[key] for fold in fold_scores if fold.get(key) is not None]
        if vals:
            aggregate[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    result = {
        "folds": fold_scores,
        "cross_validation": aggregate,
        "split_fingerprint": fingerprint([(ids[a], ids[b]) for a, b in splits]),
        "feature_schema": schema,
        "warning": "Duplicate feature rows cross at least one evaluation split." if repeated else None,
        "labels": labels,
    }
    samples = None
    if predictions:
        active = np.concatenate([part[0] for part in sample_parts])
        predicted = np.concatenate([part[1] for part in sample_parts])
        prob = np.vstack([part[2] for part in sample_parts]) if sample_parts[0][2] is not None else None
        values, details = evaluate(y[active], predicted, labels, prob)
        fold_numbers = np.repeat(np.arange(1, len(sample_parts) + 1), [len(part[0]) for part in sample_parts])
        confidence = prob.max(axis=1).tolist() if prob is not None else [None] * len(active)
        probabilities_by_sample = prob.tolist() if prob is not None else [None] * len(active)
        samples = []
        for j, index in enumerate(active):
            actual, estimate = y[index], predicted[j]
            samples.append(
                {
                    "sample_id": int(ids[index]),
                    "actual": labels[actual] if labels else float(actual),
                    "predicted": labels[estimate] if labels else float(estimate),
                    "fold": int(fold_numbers[j]),
                    "confidence": confidence[j],
                    "probabilities": probabilities_by_sample[j],
                    "error": float(abs(estimate - actual)) if not labels else int(actual != estimate),
                }
            )
        result.update(metrics=values, **details)
    if fit_final:
        progress(
            "Refitting on development data for holdout, or all eligible data after cross-validation",
            len(splits),
            len(splits) + 1,
        )
        final_index = splits[0][0] if len(splits) == 1 else np.arange(len(x))
        model.fit(x.iloc[final_index], y[final_index])
        result["fit_sample_ids"] = clean(ids[final_index])
        result["evaluation_sample_ids"] = clean(ids[active]) if predictions else []
    result["duration"] = round(time.monotonic() - started, 3)
    result = clean(result)
    if samples is not None:
        result["samples"] = samples
    return result, model


def cluster(frame, x, pipeline, config, schema, progress, started):
    if len(x) > 10000:
        raise ValueError("Clustering is limited to 10,000 rows")
    progress("Fitting preprocessing and clustering", 0, 3)
    transformed = pipeline[:-1].fit_transform(x)
    estimator = pipeline[-1]
    assigned = estimator.fit_predict(transformed)
    valid = assigned != -1
    counts = pd.Series(assigned).value_counts().sort_index()
    values = {"clusters": int((counts.index != -1).sum()), "noise": int((~valid).sum())}
    if hasattr(estimator, "inertia_"):
        values["inertia"] = estimator.inertia_
    if 1 < values["clusters"] < int(valid.sum()):
        vectors, groups = transformed[valid], assigned[valid]
        values.update(
            silhouette=metrics.silhouette_score(
                vectors, groups, sample_size=min(len(vectors), 2000), random_state=config["seed"]
            ),
            davies_bouldin=metrics.davies_bouldin_score(vectors, groups),
            calinski_harabasz=metrics.calinski_harabasz_score(vectors, groups),
        )
    progress(f"Computing {config['reduction'].upper()} embedding", 1, 3)
    n = config["dimensions"]
    if config["reduction"] == "pca":
        reducer = PCA(n_components=min(n, transformed.shape[1]), random_state=config["seed"])
    elif config["reduction"] == "tsne":
        if len(x) > 4000:
            raise ValueError("t-SNE is limited to 4,000 rows")
        reducer = TSNE(
            n_components=n, init="random", perplexity=min(30, len(x) - 1), random_state=config["seed"], n_jobs=1
        )
    else:
        from umap import UMAP

        reducer = UMAP(n_components=n, n_neighbors=min(15, len(x) - 1), random_state=config["seed"], n_jobs=1)
    embedding = reducer.fit_transform(transformed)
    if embedding.shape[1] < n:
        embedding = np.pad(embedding, ((0, 0), (0, n - embedding.shape[1])))
    points = [
        {"sample_id": key, "cluster": group, "coordinates": point}
        for key, group, point in zip(frame[ROW], assigned, embedding, strict=True)
    ]
    return clean(
        {
            "metrics": values,
            "embedding": points,
            "cluster_sizes": counts.to_dict(),
            "feature_schema": schema,
            "explained_variance": getattr(reducer, "explained_variance_ratio_", []),
            "components": getattr(reducer, "components_", []),
            "labels": [],
            "folds": [],
            "cross_validation": {},
            "split_fingerprint": fingerprint(frame[ROW].tolist()),
            "duration": round(time.monotonic() - started, 3),
        }
    ), pipeline


def predict(pipeline, frame, schema, labels, *, include_probabilities=True):
    if not hasattr(pipeline, "predict"):
        raise ValueError("This clustering algorithm has no out-of-sample prediction")
    x = inputs(frame, schema)
    started = time.monotonic()
    estimates = pipeline.predict(x)
    probability = probabilities(pipeline, x, labels) if include_probabilities else None
    return clean(
        {
            "latency_ms": (time.monotonic() - started) * 1000,
            "predictions": [
                {
                    "prediction": labels[value] if labels else value,
                    "probabilities": [
                        {"label": label, "probability": score}
                        for label, score in zip(labels, probability[i], strict=True)
                    ]
                    if probability is not None
                    else [],
                }
                for i, value in enumerate(estimates)
            ],
        }
    )
