"""Version-aware data access and shared figure primitives."""

import os
import re

import numpy as np
import pandas as pd
from pandas.api import types

from .. import data, store
from .catalog import CHARTS

POINT_LIMIT = max(300, min(10000, int(os.getenv("LAB_EDA_POINTS", "3500"))))
HEAVY_LIMIT = max(1000, min(30000, int(os.getenv("LAB_EDA_HEAVY_ROWS", "8000"))))
GROUP_LIMIT = 12
MISSING = "(missing)"
PALETTES = {
    "studio": ["#9873f5", "#43bca8", "#f39a78", "#5fa8ed", "#cf76bb", "#b7c866"],
    "ocean": ["#438fe3", "#35b2ad", "#8e83eb", "#6ac687", "#f6aa65", "#ef7eaf"],
    "ember": ["#ea805f", "#d968a3", "#eab854", "#7c89e7", "#47b2af", "#a6c36c"],
}
FILTER_COMPARE = {"gt": "gt", "ge": "ge", "lt": "lt", "le": "le"}


def time_values(series, date_format=""):
    if types.is_numeric_dtype(series.dtype):
        raise ValueError("Map a timestamp column with ISO dates or datetime values.")
    return pd.to_datetime(series, format=date_format or "mixed", errors="coerce", utc=True)


def column_kind(series):
    dtype = series.dtype
    if types.is_bool_dtype(dtype):
        return "bool"
    if types.is_numeric_dtype(dtype):
        return "num"
    if types.is_datetime64_any_dtype(dtype):
        return "time"
    present = series.dropna()
    probe = present.head(120).astype(str)
    if len(probe) and probe.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:$|[ T])").mean() >= 0.8:
        if time_values(probe).notna().mean() >= 0.8:
            return "time"
    return "cat"


def compatible(actual, requested):
    return requested == "any" or actual == requested or actual == "bool" and requested == "cat"


def numeric(series):
    return pd.to_numeric(series, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def cleaned(frame):
    valid = frame.select_dtypes(include="number").columns.drop(data.ROW, errors="ignore")
    if len(valid):
        frame = frame.copy(deep=False)
        for name in valid:
            series = frame[name]
            if np.isinf(series.to_numpy(dtype=float, na_value=np.nan)).any():
                frame[name] = numeric(series)
    return frame


def filter_frame(frame, filters):
    mask = pd.Series(True, index=frame.index)
    for item in filters:
        if item.operator == "in_ids":
            if item.column != data.ROW:
                raise ValueError("A selected-row filter must use the sample ID.")
            try:
                ids = [int(value) for value in item.value.split(",")]
            except ValueError as error:
                raise ValueError("Enter comma-separated source row IDs.") from error
            if len(ids) > 100:
                raise ValueError("Select at most 100 source rows.")
            mask &= frame[data.ROW].isin(ids)
            continue
        if item.column == data.ROW or item.column not in frame:
            raise ValueError(f"Unknown filter column: {item.column}")
        series = frame[item.column]
        kind = column_kind(series)
        if kind == "num":
            series = numeric(series)
        if item.operator in {"missing", "present"}:
            matched = series.isna() if item.operator == "missing" else series.notna()
        elif item.operator == "contains":
            matched = series.astype("string").str.contains(item.value, case=False, regex=False, na=False)
        elif kind == "num":
            value = float(item.value)
            if not np.isfinite(value):
                raise ValueError("A numeric filter needs a finite value.")
            comparison = {"eq": "eq", "ne": "ne", **FILTER_COMPARE}[item.operator]
            matched = series.notna() & getattr(series, comparison)(value)
        elif kind == "time":
            value = pd.to_datetime(item.value, errors="coerce", utc=True)
            if pd.isna(value):
                raise ValueError("A date filter needs an ISO date or timestamp.")
            comparison = {"eq": "eq", "ne": "ne", **FILTER_COMPARE}[item.operator]
            timestamps = time_values(series)
            matched = timestamps.notna() & getattr(timestamps, comparison)(value)
        else:
            if item.operator not in {"eq", "ne"}:
                raise ValueError("Ordered comparisons need a numeric or time column.")
            text = series.astype("string").str.casefold()
            matched = getattr(text, item.operator)(item.value.casefold())
        mask &= matched.fillna(False)
    return frame.loc[mask] if filters else frame


def read_frame(version, spec=None, *, all_columns=False):
    version_info = store.get("version", version)
    columns = [entry["name"] for entry in version_info["columns"]]
    selected = None
    if spec is not None:
        fields = [*spec.columns.values(), *spec.features, *(item.column for item in spec.filters)]
        if spec.target:
            fields.append(spec.target)
        if set(fields) - (set(columns) | {data.ROW}):
            raise ValueError("At least one selected column does not exist in this dataset version.")
        if fields and not all_columns:
            selected = list(dict.fromkeys([data.ROW, *fields]))
    frame = data.frame_for(version, columns=selected)
    return filter_frame(frame, spec.filters) if spec is not None else frame


def chart_for(spec, frame):
    chart = CHARTS.get(spec.chart)
    if chart is None:
        raise ValueError("Choose a chart from the EDA catalog.")
    metadata = chart.public()
    fields = metadata["required"] | metadata["optional"]
    if set(spec.columns) - set(fields):
        raise ValueError("An input role does not apply to this chart.")
    for role, kind in fields.items():
        name = spec.columns.get(role)
        if not name:
            if role in metadata["required"]:
                raise ValueError(f"Map the {role} column for {chart.name}.")
        else:
            actual = column_kind(frame[name]) if name in frame and name != data.ROW else None
            manual_time = kind == "time" and actual == "cat" and bool(spec.date_format)
            if actual is None or not (compatible(actual, kind) or manual_time):
                raise ValueError(f"{role} needs a compatible column ({kind}).")
    if len(set(spec.features)) != len(spec.features) or len(spec.features) < chart.minimum_features:
        raise ValueError(f"Select at least {chart.minimum_features} distinct feature columns.")
    feature_type = chart.feature_type
    if chart.family == "association" and spec.method == "cramers":
        feature_type = "cat"
    elif chart.family == "association" and spec.method in {"point_biserial", "mutual_information", "eta"}:
        feature_type = "any"
    for name in spec.features:
        if name == data.ROW or name not in frame or not compatible(column_kind(frame[name]), feature_type):
            raise ValueError("At least one selected feature has an incompatible type.")
    if spec.target and (spec.target not in frame or spec.target == data.ROW):
        raise ValueError("Select an existing target.")
    if chart.family == "target" and not spec.target:
        raise ValueError("Select a target column before running target analysis.")
    return chart


def sampled(frame, limit=POINT_LIMIT):
    return frame.sample(n=limit, random_state=42).sort_index() if len(frame) > limit else frame


def capped_categories(series, limit=GROUP_LIMIT):
    values = series.astype("string")
    existing = set(values.dropna().unique())
    missing = MISSING
    while missing in existing:
        missing += " "
    other = "(other)"
    while other in existing:
        other += " "
    values = values.fillna(missing)
    common = values.value_counts().head(limit).index
    return values.where(values.isin(common), other)


def groups(frame, spec, *, role="color"):
    if role not in spec.columns:
        return [("", frame)]
    return list(frame.groupby(capped_categories(frame[spec.columns[role]]), sort=False, observed=True))


def numerical_columns(frame):
    return [name for name in frame if name != data.ROW and column_kind(frame[name]) == "num"]


def trace(kind, **fields):
    return {"type": kind, **fields}


def line(x, y, name="", **fields):
    return trace("scatter", x=x, y=y, name=name, mode="lines", **fields)


def points(x, y, name="", **fields):
    if "customdata" in fields:
        fields.setdefault("meta", "source-rows")
    return trace("scattergl" if len(x) > 1600 else "scatter", x=x, y=y, name=name, mode="markers", **fields)


def heat(x, y, z, **fields):
    return trace("heatmap", x=x, y=y, z=np.asarray(z), **fields)


def table(rows):
    if isinstance(rows, pd.DataFrame):
        rows = rows.to_dict("records")
    if not rows:
        raise ValueError("No results match these settings.")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    return trace(
        "table",
        header={"values": keys, "fill": {"color": "#463769"}, "font": {"color": "#ffffff"}},
        cells={
            "values": [[row.get(key) for row in rows] for key in keys],
            "fill": {"color": "#ebe6f8"},
            "font": {"color": "#211733"},
        },
    )


def point_ids(frame):
    return frame[data.ROW].to_numpy()


def plot(data_, rows, *, layout=None, sample=None, notes=()):
    return {"data": data_, "data_rows": rows, "layout": layout or {}, "sample": sample, "notes": list(notes)}


def statistical_summary(series, alpha=0.05):
    from scipy import stats

    values = numeric(series).dropna()
    count = len(values)
    if not count:
        return {"count": 0}
    quantiles = values.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    mean, sd = values.mean(), values.std()
    half = stats.t.ppf(1 - alpha / 2, count - 1) * sd / np.sqrt(count) if count > 1 else np.nan
    return {
        "count": count,
        "mean": mean,
        "median": quantiles.loc[0.5],
        "mode": values.mode().iloc[0],
        "minimum": values.min(),
        "maximum": values.max(),
        "range": values.max() - values.min(),
        "variance": values.var(),
        "std": sd,
        "p05": quantiles.loc[0.05],
        "q1": quantiles.loc[0.25],
        "q3": quantiles.loc[0.75],
        "p95": quantiles.loc[0.95],
        "iqr": quantiles.loc[0.75] - quantiles.loc[0.25],
        "skewness": values.skew(),
        "excess_kurtosis": values.kurt(),
        "mad": stats.median_abs_deviation(values),
        "cv": sd / mean if mean > 0 else None,
        "mean_ci_lower": mean - half,
        "mean_ci_upper": mean + half,
    }


def recommend(columns, target=""):
    numbers = [item["name"] for item in columns if item["kind"] == "num" and item["unique"] > 1]
    categories = [item["name"] for item in columns if item["kind"] in {"cat", "bool"} and 1 < item["unique"] <= 30]
    times = [item["name"] for item in columns if item["kind"] == "time"]
    aliases = {
        re.sub(r"[^a-z0-9]", "", item["name"].lower()): item["name"] for item in columns if item["kind"] == "num"
    }
    price = next(
        (
            aliases[key]
            for key in [
                "price",
                "close",
                "adjustedclose",
                "cost",
                "rate",
                "usdperhour",
                "priceperhour",
                "retailprice",
                "unitprice",
                "priceusd",
            ]
            if key in aliases
        ),
        None,
    )
    results = []

    def add(chart, fields, reason, features=()):
        results.append({"chart": chart, "columns": fields, "reason": reason, "features": list(features)})

    if times and price:
        add("price_step", {"time": times[0], "y": price}, "A time column and a price-like numeric field are available.")
    if times and all(field in aliases for field in ("open", "high", "low", "close")):
        add(
            "candle",
            {"time": times[0], **{field: aliases[field] for field in ("open", "high", "low", "close")}},
            "All four OHLC fields are available. Verify their units and timestamp granularity.",
        )
    if price and len(categories) >= 2:
        dimensions = sorted(
            categories, key=lambda name: 0 if any(word in name.lower() for word in ("provider", "region")) else 1
        )
        add(
            "cloud_price_mix",
            {"x": dimensions[0], "color": dimensions[1], "y": price},
            "The price field can be compared across two categories. Filter to comparable units and SKUs.",
        )
    if numbers:
        first = numbers[0]
        add("histogram", {"x": first}, "Inspect the shape and frequency of a numeric column.")
        add("qq", {"x": first}, "Check how a numeric distribution differs from a normal reference.")
        if categories:
            add(
                "group_violin",
                {"x": first, "color": categories[0]},
                "Compare a numeric distribution across categories.",
            )
        if times:
            add("time_line", {"time": times[0], "y": first}, "Inspect a numeric feature in timestamp order.")
    if len(numbers) >= 2:
        add("scatter", {"x": numbers[0], "y": numbers[1]}, "Inspect the relationship between two numerical features.")
        add("correlation", {}, "Compare numeric features for pairwise association.", numbers[:8])
    if categories:
        add("count", {"x": categories[0]}, "Inspect frequencies in a categorical column.")
    if any(item["missing"] for item in columns):
        add("missing", {}, "The profile found missing values.")
    if target and any(item["name"] == target and item["unique"] > 1 for item in columns):
        add("target_distribution", {}, "A target is selected. Start by examining its distribution.")
    return results


def profile(frame, target=""):
    columns, insights = [], []
    visible = frame.drop(columns=data.ROW, errors="ignore")
    rows = len(visible)
    for name, series in visible.items():
        kind = column_kind(series)
        entry = {
            "name": name,
            "dtype": str(series.dtype),
            "kind": kind,
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique()),
            "infinite": 0,
            "outliers": 0,
        }
        if kind == "num":
            values = numeric(series)
            entry["infinite"] = int(values.isna().sum() - series.isna().sum())
            entry["missing"] += entry["infinite"]
            entry["unique"] = int(values.nunique())
            entry["statistics"] = statistical_summary(values)
            lo, hi = values.quantile([0.25, 0.75])
            entry["outliers"] = int(((values < lo - 1.5 * (hi - lo)) | (values > hi + 1.5 * (hi - lo))).sum())
            if abs(entry["statistics"].get("skewness", 0)) > 1:
                insights.append(f"{name} has strong {'right' if entry['statistics']['skewness'] > 0 else 'left'} skew.")
        elif kind in {"cat", "bool"}:
            entry["levels"] = [
                {"value": str(value), "count": count} for value, count in series.value_counts().head(8).items()
            ]
        elif kind == "time":
            dates = time_values(series)
            entry["date_start"], entry["date_end"] = dates.min(), dates.max()
            entry["invalid_time"] = int(dates.isna().sum() - series.isna().sum())
            entry["time_duplicates"] = int(dates.dropna().duplicated().sum())
            timestamps = pd.DatetimeIndex(dates.dropna().unique()).sort_values()
            entry["inferred_frequency"] = pd.infer_freq(timestamps) if len(timestamps) >= 3 else None
        if rows and entry["missing"] / rows >= 0.2:
            insights.append(f"{name} has {entry['missing'] / rows:.1%} missing or non-finite values.")
        if entry["outliers"]:
            insights.append(f"{name} has {entry['outliers']} IQR outlier flags.")
        entry["constant"] = entry["unique"] <= 1
        entry["high_cardinality"] = kind == "cat" and entry["unique"] >= 30 and rows and entry["unique"] / rows >= 0.35
        entry["possible_identifier"] = (
            rows >= 8
            and entry["unique"] >= 0.98 * rows
            and (kind == "cat" or bool(re.search(r"(?:^|_)(?:id|key|uuid)(?:$|_)", name, flags=re.I)))
        )
        if entry["high_cardinality"]:
            insights.append(f"{name} has {entry['unique']} distinct values.")
        if name == target and entry.get("levels") and rows and entry["levels"][0]["count"] / rows >= 0.8:
            insights.append(f"{target} has a dominant class in the filtered data.")
        columns.append(entry)
    numeric_names = [col["name"] for col in columns if col["kind"] == "num" and col["unique"] > 1][:12]
    if len(numeric_names) >= 2:
        bounded = sampled(frame[numeric_names], HEAVY_LIMIT)
        matrix = bounded.apply(numeric).corr(min_periods=12)
        pairs = [
            (abs(matrix.iloc[i, j]), matrix.index[i], matrix.columns[j], matrix.iloc[i, j])
            for i in range(len(matrix))
            for j in range(i)
            if pd.notna(matrix.iloc[i, j])
        ]
        if pairs:
            strength, first, second, value = max(pairs)
            if strength >= 0.8:
                scope = " in the deterministic sample" if len(bounded) < rows else ""
                insights.append(f"{first} and {second} have a Pearson correlation of {value:.2f}{scope}.")
    return data.clean(
        {
            "rows": rows,
            "column_count": len(columns),
            "memory_bytes": int(visible.memory_usage(index=True, deep=True).sum()),
            "missing": sum(col["missing"] for col in columns),
            "duplicates": int(visible.duplicated().sum()),
            "infinite": sum(col["infinite"] for col in columns),
            "outliers": sum(col["outliers"] for col in columns),
            "types": {kind: sum(col["kind"] == kind for col in columns) for kind in ("num", "cat", "bool", "time")},
            "constants": sum(col["constant"] for col in columns),
            "identifiers": sum(col["possible_identifier"] for col in columns),
            "high_cardinality": sum(col["high_cardinality"] for col in columns),
            "columns": columns,
            "insights": insights[:24],
            "recommendations": recommend(columns, target),
        }
    )
