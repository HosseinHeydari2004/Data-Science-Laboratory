"""Association, quality, anomaly and statistical analysis for EDA."""

import warnings

import numpy as np
import pandas as pd
from scipy import cluster, spatial, stats
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from ..data import ROW
from .core import (
    HEAVY_LIMIT,
    POINT_LIMIT,
    capped_categories,
    column_kind,
    groups,
    heat,
    line,
    numeric,
    plot,
    point_ids,
    points,
    sampled,
    statistical_summary,
    table,
    time_values,
    trace,
)
from .distributions import categorical, distribution, relationships


def category_codes(series):
    return pd.factorize(series, sort=False)[0]


def mutual_info(a, b, ka, kb):
    from sklearn.metrics import mutual_info_score

    discrete_a, discrete_b = ka in {"cat", "bool"}, kb in {"cat", "bool"}
    if discrete_a and discrete_b:
        return mutual_info_score(category_codes(a), category_codes(b))
    left = category_codes(a) if discrete_a else numeric(a).to_numpy()
    right = category_codes(b) if discrete_b else numeric(b).to_numpy()
    if discrete_b and pd.Series(right).value_counts().min() < 2:
        return np.nan
    estimator = mutual_info_classif if discrete_b else mutual_info_regression
    return estimator(left.reshape(-1, 1), right, discrete_features=[discrete_a], random_state=42)[0]


def associate(left, right, method):
    pair = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
    a, b = pair.left, pair.right
    if len(a) < 4 or a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    ka, kb = column_kind(a), column_kind(b)
    if method == "cramers":
        cross = pd.crosstab(capped_categories(a), capped_categories(b))
        chi2 = stats.chi2_contingency(cross, correction=False)[0]
        return np.sqrt(chi2 / (len(a) * min(cross.shape[i] - 1 for i in (0, 1))))
    if method == "mutual_information":
        return mutual_info(a, b, ka, kb)
    if method == "point_biserial":
        categorical, value = (a, b) if ka != "num" or (kb == "num" and a.nunique() == 2) else (b, a)
        if categorical.nunique() != 2 or column_kind(value) != "num":
            return np.nan
        return stats.pointbiserialr(category_codes(categorical), numeric(value)).statistic
    if method == "eta":
        categorical, value = (a, b) if ka != "num" else (b, a)
        if column_kind(value) != "num" or column_kind(categorical) == "num":
            return np.nan
        value = numeric(value)
        segments = value.groupby(capped_categories(categorical), observed=True)
        between = (segments.count() * (segments.mean() - value.mean()) ** 2).sum()
        total = ((value - value.mean()) ** 2).sum()
        return np.sqrt(between / total) if total > 0 else np.nan
    return numeric(a).corr(numeric(b), method=method)


def correlation_analysis(frame, spec):
    names = spec.features
    method = spec.method or "pearson"
    if method not in {"pearson", "spearman", "kendall", "cramers", "mutual_information", "point_biserial", "eta"}:
        raise ValueError("Choose an available association method.")
    if spec.chart == "vif":
        if any(column_kind(frame[name]) != "num" for name in names):
            raise ValueError("VIF requires numerical features.")
        matrix = frame[names].apply(numeric).dropna()
        if len(matrix) <= len(names):
            raise ValueError("VIF requires more complete rows than selected features.")
        x = StandardScaler().fit_transform(matrix)
        rows = []
        for i, name in enumerate(names):
            y = x[:, i]
            other = np.delete(x, i, axis=1)
            base = y @ y
            residual = y - other @ np.linalg.lstsq(other, y, rcond=None)[0]
            error = residual @ residual
            rows.append(
                {
                    "feature": name,
                    "vif": base / error if base and error > 1e-12 else None,
                    "status": "constant" if not base else "collinear" if error <= 1e-12 else "estimated",
                }
            )
        return plot(
            [table(rows)],
            rows,
            notes=["A high VIF indicates linear multicollinearity. Collinear features have unbounded VIF."],
        )
    subset = sampled(frame, HEAVY_LIMIT) if method in {"mutual_information", "kendall", "cramers"} else frame
    if method in {"pearson", "spearman", "kendall"}:
        matrix = subset[names].apply(numeric).corr(method=method, min_periods=4).to_numpy()
    else:
        matrix = np.full((len(names), len(names)), np.nan)
        for i, x in enumerate(names):
            for j, y in enumerate(names[: i + 1]):
                value = associate(subset[x], subset[y], method)
                matrix[i, j] = matrix[j, i] = value
    notes = ["Observed statistical association does not establish causation. Coefficients use pairwise available rows."]
    if method == "mutual_information":
        notes.append("Mutual information uses natural-log units and is not bounded to 1.")
    info = (
        {"shown": len(subset), "total": len(frame), "method": "Deterministic sample, seed 42"}
        if len(subset) < len(frame)
        else None
    )
    pairs = [
        {"left": names[i], "right": names[j], "coefficient": matrix[i, j]}
        for i in range(len(names))
        for j in range(i)
        if np.isfinite(matrix[i, j])
    ]
    pairs.sort(key=lambda record: abs(record["coefficient"]), reverse=True)
    kind = spec.chart
    if kind in {"correlation_ranking", "correlated_pairs", "correlation_network"}:
        cutoff = spec.threshold if spec.threshold != 1.5 else 0.7
        selected = (
            pairs if kind == "correlation_ranking" else [row for row in pairs if abs(row["coefficient"]) >= cutoff]
        )
        if not selected:
            raise ValueError("No finite associations meet the current threshold.")
        if kind == "correlated_pairs":
            return plot([table(selected[:80])], selected, sample=info, notes=notes)
        if kind == "correlation_network":
            angles = np.linspace(0, 2 * np.pi, len(names), endpoint=False)
            positions = {name: (np.cos(a), np.sin(a)) for name, a in zip(names, angles, strict=True)}
            edge_x, edge_y = [], []
            for row in selected:
                a, b = positions[row["left"]], positions[row["right"]]
                edge_x.extend([a[0], b[0], None])
                edge_y.extend([a[1], b[1], None])
            return plot(
                [
                    line(edge_x, edge_y, "Associations", hoverinfo="skip", line={"width": 1, "color": "#9888b9"}),
                    trace(
                        "scatter",
                        x=np.cos(angles),
                        y=np.sin(angles),
                        text=names,
                        mode="markers+text",
                        textposition="top center",
                        name="Features",
                    ),
                ],
                selected,
                sample=info,
                notes=notes,
                layout={"xaxis": {"visible": False}, "yaxis": {"visible": False}},
            )
        selected = selected[:30]
        return plot(
            [
                trace(
                    "bar",
                    x=[row["coefficient"] for row in selected],
                    y=[f"{row['left']} / {row['right']}" for row in selected],
                    orientation="h",
                )
            ],
            pairs,
            sample=info,
            notes=notes,
        )
    if kind == "clustered_correlation":
        absolute = np.nan_to_num(np.abs(matrix), nan=0.0)
        scale = max(1, absolute.max())
        distance = 1 - absolute / scale
        np.fill_diagonal(distance, 0.0)
        order = cluster.hierarchy.leaves_list(
            cluster.hierarchy.linkage(spatial.distance.squareform(distance), method="average")
        )
        names, matrix = [names[i] for i in order], matrix[np.ix_(order, order)]
    rows = pd.DataFrame(matrix, index=names, columns=names).rename_axis("feature").reset_index().to_dict("records")
    color = (
        {"colorscale": "RdBu", "zmin": -1, "zmax": 1} if method != "mutual_information" else {"colorscale": "Viridis"}
    )
    return plot(
        [table(rows) if kind == "correlation_matrix" else heat(names, names, matrix, **color)],
        rows,
        sample=info,
        notes=notes,
    )


def quality_chart(frame, spec):
    kind = spec.chart
    cols = [name for name in frame if name != ROW]
    visible = frame[cols]
    missing = visible.isna()
    if kind in {"missing", "missing_percentage", "unique", "dtype", "duplicates", "quality_summary"}:
        if kind == "dtype":
            counts = pd.Series([column_kind(visible[name]) for name in cols]).value_counts()
            rows = [{"type": label, "count": value} for label, value in counts.items()]
            return plot([trace("bar", x=counts.index.tolist(), y=counts.to_numpy())], rows)
        if kind == "duplicates":
            repeated = visible.duplicated()
            counts = [int((~repeated).sum()), int(repeated.sum())]
            rows = [
                {"type": group, "count": count}
                for group, count in zip(["First occurrence", "Duplicate"], counts, strict=True)
            ]
            return plot([trace("bar", x=[row["type"] for row in rows], y=counts)], rows)
        count = missing.sum()
        distinct = visible.nunique()
        percent = (100 * count / len(frame)).round(4)
        rows = [
            {
                "column": name,
                "dtype": str(visible[name].dtype),
                "missing": count[name],
                "missing_percent": percent[name],
                "unique": distinct[name],
            }
            for name in cols
        ]
        if kind == "quality_summary":
            return plot([table(rows)], rows)
        value = {"missing": count, "missing_percentage": percent, "unique": distinct}[kind]
        return plot([trace("bar", x=cols, y=value.to_numpy())], rows)
    if kind in {"missing_matrix", "missing_heatmap"}:
        selected = sampled(frame, min(450, POINT_LIMIT))
        result = missing.loc[selected.index, cols]
        ids = point_ids(selected)
        rows = result.assign(sample_id=ids).to_dict("records")
        return plot(
            [
                heat(
                    cols,
                    ids,
                    result.astype(int).to_numpy(),
                    colorscale=[[0, "#423e58"], [1, "#f083aa"]],
                    showscale=False,
                    customdata=np.repeat(ids[:, None], len(cols), axis=1),
                    meta="source-rows",
                )
            ],
            rows,
            sample={"shown": len(selected), "total": len(frame), "method": "Deterministic sample, seed 42"}
            if len(selected) < len(frame)
            else None,
        )
    if kind == "missing_correlation":
        cols = spec.features or cols[:18]
        matrix = missing[cols].astype(int).corr()
        return plot(
            [heat(cols, cols, matrix.to_numpy(), zmin=-1, zmax=1, colorscale="RdBu")],
            matrix.rename_axis("column").reset_index().to_dict("records"),
        )
    if kind == "missing_by_row":
        counts = missing.sum(axis=1).value_counts().sort_index()
        return plot(
            [trace("bar", x=counts.index.to_numpy(), y=counts.to_numpy())],
            [{"missing": k, "rows": n} for k, n in counts.items()],
        )
    if kind == "missing_patterns":
        # Pack bits in a byte array before grouping; avoid one Python string per source row.
        packed = np.packbits(missing.to_numpy(), axis=1)
        patterns, counts = np.unique(packed, axis=0, return_counts=True)
        top = np.argsort(-counts)[:24]
        rows = [
            {
                "pattern": ", ".join(np.asarray(cols)[np.unpackbits(patterns[i])[: len(cols)].astype(bool)])
                or "Complete",
                "rows": counts[i],
            }
            for i in top
        ]
        return plot(
            [trace("bar", x=[row["rows"] for row in rows], y=[row["pattern"] for row in rows], orientation="h")],
            rows,
            notes=["Displays the 24 most frequent missingness patterns."],
        )
    name = spec.columns["x"]
    if kind == "missing_group":
        rates = (
            missing[name]
            .groupby(capped_categories(frame[spec.columns["color"]]), observed=True)
            .agg(["sum", "count", "mean"])
        )
        rows = rates.rename_axis("group").reset_index().to_dict("records")
        return plot([trace("bar", x=rates.index.tolist(), y=(rates["mean"] * 100).to_numpy())], rows)
    timestamp = time_values(frame[spec.columns["time"]])
    valid = timestamp.notna()
    frequency = "MS" if spec.frequency == "native" else spec.frequency
    period = (
        timestamp[valid]
        .dt.tz_localize(None)
        .dt.to_period(frequency.replace("MS", "M").replace("QS", "Q").replace("YS", "Y"))
    )
    rates = missing.loc[valid, name].groupby(period, observed=True).agg(["sum", "count", "mean"])
    rows = rates.assign(period=rates.index.astype(str)).to_dict("records")
    return plot([line(rates.index.astype(str).tolist(), (rates["mean"] * 100).to_numpy(), name)], rows)


def anomaly_result(frame, names, spec):
    method = spec.method or "iqr"
    values = frame[names].apply(numeric).dropna()
    if len(values) < 4:
        raise ValueError("Outlier detection needs at least four complete rows.")
    if method in {"isolation_forest", "lof", "mahalanobis"}:
        subset = sampled(values, HEAVY_LIMIT)
        if method == "isolation_forest":
            model = IsolationForest(contamination=spec.contamination, random_state=42).fit(subset)
            scores, flags = -model.score_samples(subset), model.predict(subset) < 0
        elif method == "lof":
            model = LocalOutlierFactor(n_neighbors=min(20, len(subset) - 1), contamination=spec.contamination)
            flags = model.fit_predict(subset) < 0
            scores = -model.negative_outlier_factor_
        else:
            scores = LedoitWolf().fit(subset).mahalanobis(subset)
            flags = scores > np.quantile(scores, 1 - spec.contamination)
    else:
        subset = values
        if method == "iqr":
            q1, q3 = subset.quantile(0.25), subset.quantile(0.75)
            scale = q3 - q1
            distance = np.maximum(q1 - subset, subset - q3).clip(lower=0)
            score = (
                distance.divide(scale.replace(0, np.nan))
                .fillna(0)
                .mask((distance > 0) & (scale == 0), spec.threshold + 1)
            )
        elif method in {"zscore", "modified_zscore"}:
            center = subset.mean() if method == "zscore" else subset.median()
            spread = subset.std(ddof=0) if method == "zscore" else (subset - center).abs().median() / 0.67448975
            distance = (subset - center).abs()
            score = (
                distance.divide(spread.replace(0, np.nan))
                .fillna(0)
                .mask((distance > 0) & (spread == 0), spec.threshold + 1)
            )
        else:
            raise ValueError("Choose IQR, Z-score, modified Z-score, Isolation Forest, LOF or Mahalanobis.")
        scores = score.max(axis=1).to_numpy()
        flags = scores > spec.threshold
    return subset, scores, flags, len(values)


def anomaly_chart(frame, spec):
    from .core import point_ids

    kind = spec.chart
    names = spec.features or [spec.columns[key] for key in ("x", "y") if key in spec.columns]
    if kind in {"outlier_frequency", "outlier_percentage"}:
        if spec.method in {"isolation_forest", "lof", "mahalanobis"}:
            raise ValueError("Per-feature flag counts require a univariate rule such as IQR or Z-score.")
        rows = []
        for name in names:
            if numeric(frame[name]).count() < 4:
                continue
            _, _, flags, total = anomaly_result(frame, [name], spec)
            rows.append({"feature": name, "outliers": flags.sum(), "percent": 100 * flags.sum() / total})
        if not rows:
            raise ValueError("No selected column has enough complete observations.")
        key = "outliers" if kind == "outlier_frequency" else "percent"
        return plot([trace("bar", x=[r["feature"] for r in rows], y=[r[key] for r in rows])], rows)
    subset, scores, flags, total = anomaly_result(frame, names, spec)
    values = subset.copy()
    values["sample_id"], values["score"], values["flag"] = point_ids(frame.loc[values.index]), scores, flags
    shown = sampled(values)
    if kind == "anomaly_projection":
        coords = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(subset))
        values["component_1"], values["component_2"] = coords.T
        shown = values.loc[shown.index]
    traces = []
    for flag, block in shown.groupby("flag", sort=True):
        title = "Flagged" if flag else "Within rule"
        if kind in {"anomaly_projection", "outlier_scatter"}:
            x, y = (
                ("component_1", "component_2")
                if kind == "anomaly_projection"
                else (spec.columns["x"], spec.columns["y"])
            )
            traces.append(
                points(block[x].to_numpy(), block[y].to_numpy(), title, customdata=block.sample_id.to_numpy())
            )
        elif kind == "outlier_box":
            traces.append(trace("box", name=title, y=block[names[0]].to_numpy(), customdata=block.sample_id.to_numpy()))
        else:
            counts, edges = np.histogram(
                values.loc[values.flag.eq(flag), "score" if kind == "anomaly_score" else names[0]], bins=spec.bins
            )
            traces.append(trace("bar", name=title, x=(edges[1:] + edges[:-1]) / 2, y=counts, opacity=0.7))
    info = (
        {"shown": len(shown), "total": total, "method": "Deterministic sample, seed 42"} if len(shown) < total else None
    )
    return plot(
        traces,
        values,
        sample=info,
        layout={"barmode": "overlay"},
        notes=[
            f"{int(flags.sum())} flags across {len(values)} evaluated observations. Flags identify candidates for review."
        ],
    )


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.full(len(p), np.nan)
    valid = order[np.isfinite(p[order])]
    adjusted[valid] = np.minimum(1.0, np.maximum.accumulate(p[valid] * np.arange(len(valid), 0, -1)))
    return adjusted


def hypothesis_chart(frame, spec):
    kind, method = spec.chart, spec.method
    if kind == "statistics":
        rows = [
            {"column": name, **statistical_summary(frame[name], spec.alpha)}
            for name in dict.fromkeys([spec.columns["x"], *spec.features])
        ]
        return plot(
            [table(rows)],
            rows,
            notes=["Mean intervals use Student's t distribution and assume independent observations."],
        )
    name = spec.columns["x"]
    series = numeric(frame[name]).dropna()
    if kind == "normality" or method in {"shapiro", "anderson", "dagostino"}:
        rows = []
        for column in dict.fromkeys([name, *spec.features]):
            values = numeric(frame[column]).dropna()
            if len(values) < 3 or values.nunique() < 2:
                raise ValueError(f"{column} needs at least three nonconstant observations for normality tests.")
            chosen = (
                [method] if method in {"shapiro", "anderson", "dagostino"} else ["shapiro", "anderson", "dagostino"]
            )
            for test in chosen:
                tested = values
                if test == "shapiro":
                    tested = values.sample(n=5000, random_state=42) if len(values) > 5000 else values
                    statistic, pvalue = stats.shapiro(tested)
                    extras = {}
                elif test == "dagostino":
                    if len(values) < 8:
                        if method:
                            raise ValueError("D’Agostino's test requires at least eight observations.")
                        continue
                    statistic, pvalue = stats.normaltest(values)
                    extras = {}
                else:
                    try:
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", category=FutureWarning)
                            result = stats.anderson(values, dist="norm")
                        statistic, pvalue = result.statistic, None
                        extras = {
                            "critical_5pct": result.critical_values[np.argmin(abs(result.significance_level - 5))]
                        }
                    except (AttributeError, ValueError):
                        result = stats.anderson(values, dist="norm", method="interpolate")
                        statistic, pvalue, extras = result.statistic, result.pvalue, {}
                rows.append(
                    {"column": column, "test": test, "n": len(tested), "statistic": statistic, "p": pvalue, **extras}
                )
        adjust = holm([r["p"] if r["p"] is not None else np.nan for r in rows])
        for row, value in zip(rows, adjust, strict=True):
            row["holm_p"] = value
        return plot(
            [table(rows)],
            rows,
            notes=[
                "Shapiro uses at most 5,000 deterministically sampled observations. Anderson–Darling can use a 5% critical value when a p-value is unavailable."
            ],
        )
    if method == "chi_square":
        key = spec.columns.get("color")
        other = spec.target or spec.columns.get("y")
        if not key or not other or key == other:
            raise ValueError(
                "Chi-square needs two distinct categorical columns. Map one as Group and the other as Target."
            )
        if any(column_kind(frame[field]) not in {"cat", "bool"} for field in (key, other)):
            raise ValueError("Chi-square requires two categorical variables.")
        valid = frame[[key, other]].dropna()
        matrix = pd.crosstab(capped_categories(valid[key]), capped_categories(valid[other]))
        if min(matrix.shape) < 2:
            raise ValueError("Chi-square requires at least two levels in each variable.")
        statistic, p, dof, expected = stats.chi2_contingency(matrix, correction=False)
        caution = (
            "At least one expected count is below 5; the asymptotic p-value may be unreliable."
            if (expected < 5).any()
            else "Expected-count check passed (all cells ≥ 5)."
        )
        row = {
            "test": method,
            "statistic": statistic,
            "p": p,
            "df": dof,
            "n": len(valid),
            "cramers_v": np.sqrt(statistic / (len(valid) * min(matrix.shape[0] - 1, matrix.shape[1] - 1))),
        }
        return plot([table([row])], [row], notes=[caution, "The test assumes independent observations."])
    if method == "paired_t":
        if "y" not in spec.columns:
            raise ValueError("A paired t-test needs two mapped numerical columns.")
        pair = frame[[name, spec.columns["y"]]].apply(numeric).dropna().to_numpy()
        samples = [pair[:, 0], pair[:, 1]]
    elif "color" in spec.columns:
        samples = [numeric(segment[name]).dropna().to_numpy() for _, segment in groups(frame, spec)]
    elif "y" in spec.columns:
        samples = [series.to_numpy(), numeric(frame[spec.columns["y"]]).dropna().to_numpy()]
    else:
        raise ValueError("Map a second numeric column or a grouping category.")
    samples = [value for value in samples if len(value) >= 2]
    if len(samples) < 2:
        raise ValueError("At least two groups with two finite observations each are required.")
    tests = {
        "welch_t": lambda a, b: stats.ttest_ind(a, b, equal_var=False),
        "paired_t": stats.ttest_rel,
        "anova": stats.f_oneway,
        "mann_whitney": stats.mannwhitneyu,
        "kruskal": stats.kruskal,
        "levene": stats.levene,
        "ks": stats.ks_2samp,
    }
    method = method or ("welch_t" if len(samples) == 2 else "kruskal")
    if method not in tests:
        raise ValueError("Choose an available statistical test.")
    if method in {"welch_t", "paired_t", "mann_whitney", "ks"} and len(samples) != 2:
        raise ValueError("This test requires exactly two samples.")
    if method in {"welch_t", "paired_t", "anova", "levene"} and all(np.var(value) == 0 for value in samples):
        raise ValueError("This test cannot estimate variation from constant groups.")
    result = tests[method](*samples)
    row = {
        "test": method,
        "statistic": result.statistic,
        "p": result.pvalue,
        "sample_sizes": ", ".join(str(len(group)) for group in samples),
    }
    if method == "welch_t":
        a, b = samples
        pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
        row["standardized_mean_difference"] = (a.mean() - b.mean()) / pooled if pooled else None
    if method == "mann_whitney":
        row["rank_biserial"] = 2 * result.statistic / (len(samples[0]) * len(samples[1])) - 1
    guidance = {
        "paired_t": "Pairs must come from the same observation. The differences should be approximately normal.",
        "anova": "Assumes independent observations, approximately normal residuals and similar group variances.",
        "welch_t": "Welch's test allows different variances. It assumes independent observations and approximate normality for small samples.",
        "ks": "KS assesses distribution differences. Ties or discrete measurements can affect its p-value.",
    }
    return plot(
        [table([row])],
        [row],
        notes=[
            guidance.get(
                method,
                "Interpret with the sampling design and sample sizes. Statistical significance does not imply a causal effect.",
            )
        ],
    )


def multivariate(frame, spec):
    kind = spec.chart
    cols = spec.columns
    if kind == "scatter3d":
        coords = [cols[role] for role in ("x", "y", "z")]
        valid = frame.dropna(subset=coords)
        display = sampled(valid)
        traces = []
        for name, group in groups(display, spec):
            marker = {"size": 4, "opacity": 0.75}
            if "size" in cols:
                sizes = numeric(group[cols["size"]]).fillna(0).abs()
                marker["size"] = 3 + 10 * sizes / max(1.0, sizes.max())
            traces.append(
                trace(
                    "scatter3d",
                    x=group[coords[0]].to_numpy(),
                    y=group[coords[1]].to_numpy(),
                    z=group[coords[2]].to_numpy(),
                    name=name,
                    mode="markers",
                    marker=marker,
                    customdata=point_ids(group),
                    meta="source-rows",
                )
            )
        return plot(
            traces,
            display[[ROW, *dict.fromkeys(coords)]].to_dict("records"),
            layout={"scene": {f"{axis}axis": {"title": name} for axis, name in zip("xyz", coords, strict=True)}},
            sample={"shown": len(display), "total": len(valid), "method": "Deterministic sample, seed 42"}
            if len(display) < len(valid)
            else None,
        )
    if kind == "facets":
        from .schema import ChartSpec

        labels = list(frame.groupby(capped_categories(frame[cols["color"]], limit=5), sort=False, observed=True))
        traces, rows = [], []
        for i, (label, group) in enumerate(labels, 1):
            pair = ChartSpec(chart="scatter", columns={"x": cols["x"], "y": cols["y"]}, trend=spec.trend)
            result = relationships(sampled(group, max(100, POINT_LIMIT // len(labels))), pair)
            suffix = str(i) if i > 1 else ""
            traces.extend(
                {**row, "xaxis": f"x{suffix}", "yaxis": f"y{suffix}", "name": label} for row in result["data"]
            )
            rows.extend({**row, "facet": label} for row in result["data_rows"])
        return plot(
            traces,
            rows,
            layout={"grid": {"rows": (len(labels) + 1) // 2, "columns": 2, "pattern": "independent"}},
            sample={"shown": len(rows), "total": len(frame), "method": "Bounded per-facet display"}
            if len(rows) < len(frame)
            else None,
        )
    if kind == "feature_interaction":
        names = [cols[k] for k in ("x", "y", "z")]
        duplicate = len(set(names)) < 3
        if duplicate:
            raise ValueError("Choose three distinct numeric columns.")
        valid = frame[names].dropna()
        if valid.empty:
            raise ValueError("No complete observations for these columns.")
        n = min(spec.bins, 28)
        result, xe, ye, _ = stats.binned_statistic_2d(
            valid[names[0]], valid[names[1]], valid[names[2]], statistic="mean", bins=n
        )

        def center(edge):
            return (edge[:-1] + edge[1:]) / 2

        return plot(
            [heat(center(xe), center(ye), result.T, colorscale="Viridis")],
            [
                {"x": center(xe)[i], "y": center(ye)[j], "response_mean": result[i, j]}
                for i, j in np.ndindex(result.shape)
            ],
        )
    names = spec.features
    if len(names) > (8 if kind in {"pair", "scatter_matrix", "bubble_matrix", "parallel_categories"} else 12):
        raise ValueError(
            "Too many features for this display. Select up to 8 for matrices or categories, or 12 otherwise."
        )
    if kind == "parallel_categories":
        labels = frame[names].apply(capped_categories)
        grouped = labels.value_counts().head(350).reset_index(name="count")
        return plot(
            [
                trace(
                    "parcats",
                    dimensions=[{"label": key, "values": grouped[key].tolist()} for key in names],
                    counts=grouped["count"].to_numpy(),
                )
            ],
            grouped.to_dict("records"),
            notes=["Up to 350 most common grouped paths are displayed."],
        )
    matrix = frame[names].apply(numeric).dropna()
    if len(matrix) < 2:
        raise ValueError("Select at least two complete observations for this analysis.")
    display = sampled(matrix, min(950, POINT_LIMIT) if kind in {"pair", "scatter_matrix"} else POINT_LIMIT)
    ids = point_ids(frame.loc[display.index])
    info = (
        {"shown": len(display), "total": len(matrix), "method": "Deterministic sample, seed 42"}
        if len(display) < len(matrix)
        else None
    )
    output = display.assign(sample_id=ids).to_dict("records")
    group = capped_categories(frame[cols["color"]]) if "color" in cols else pd.Series("", index=frame.index)
    groups_ = group.loc[display.index]
    if kind in {"pair", "scatter_matrix", "parallel"}:
        dimensions = [{"label": key, "values": display[key].to_numpy()} for key in names]
        marker = {"color": pd.factorize(groups_)[0], "colorscale": "Viridis"}
        if kind == "parallel":
            return plot([trace("parcoords", dimensions=dimensions, line=marker)], output, sample=info)
        return plot(
            [
                trace(
                    "splom",
                    dimensions=dimensions,
                    marker={"size": 4, **marker},
                    showupperhalf=kind != "pair",
                    diagonal={"visible": kind != "pair"},
                )
            ],
            output,
            sample=info,
        )
    if kind == "bubble_matrix":
        corr = matrix.corr()
        a, b = np.meshgrid(names, names)
        value = corr.to_numpy().ravel()
        return plot(
            [
                points(
                    a.ravel(),
                    b.ravel(),
                    marker={
                        "size": 3 + np.nan_to_num(abs(value)) * 23,
                        "color": value,
                        "colorscale": "RdBu",
                        "cmin": -1,
                        "cmax": 1,
                        "showscale": True,
                    },
                )
            ],
            corr.reset_index().to_dict("records"),
        )
    finite = sampled(matrix, HEAVY_LIMIT)
    standardized = StandardScaler().fit_transform(finite)
    if kind == "radar":
        normalized = pd.DataFrame(standardized, columns=names, index=finite.index)
        means = normalized.groupby(group.loc[finite.index], observed=True).mean()
        return plot(
            [
                trace(
                    "scatterpolar",
                    r=[*row.to_list(), row.iloc[0]],
                    theta=[*names, names[0]],
                    mode="lines+markers",
                    name=label or "Mean standardized profile",
                )
                for label, row in means.iterrows()
            ],
            means.reset_index().to_dict("records"),
            notes=["Values are means expressed in standardized units; a single group is centered at zero."],
            sample={"shown": len(finite), "total": len(matrix), "method": "Deterministic sample, seed 42"}
            if len(finite) < len(matrix)
            else None,
        )
    if np.var(standardized, axis=0).sum() == 0:
        raise ValueError("PCA requires at least one varying feature.")
    model = PCA(n_components=2, random_state=42)
    embedding = pd.DataFrame(model.fit_transform(standardized), columns=["PC1", "PC2"], index=finite.index)
    estimated = (
        {"shown": len(finite), "total": len(matrix), "method": "PCA fit on a deterministic sample, seed 42"}
        if len(finite) < len(matrix)
        else None
    )
    if kind == "multivariate_density":
        count, x, y = np.histogram2d(embedding.PC1, embedding.PC2, bins=spec.bins)
        a, b = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
        return plot(
            [heat(a, b, count.T, colorscale="Viridis")],
            [{"pc1": a[i], "pc2": b[j], "count": count[i, j]} for i, j in np.ndindex(count.shape)],
            sample=estimated,
        )
    shown = sampled(embedding)
    tags = group.loc[shown.index]
    traces = [
        points(
            rows.PC1.to_numpy(),
            rows.PC2.to_numpy(),
            label or "Observations",
            customdata=point_ids(frame.loc[rows.index]),
        )
        for label, rows in shown.groupby(tags, sort=False)
    ]
    if len(shown) < len(matrix):
        estimated = {"shown": len(shown), "total": len(matrix), "method": "Bounded PCA fit and deterministic display"}
    return plot(
        traces,
        embedding.assign(sample_id=point_ids(frame.loc[embedding.index])).to_dict("records"),
        sample=estimated,
        notes=[
            f"Explained variance: PC1 {model.explained_variance_ratio_[0]:.1%}, PC2 {model.explained_variance_ratio_[1]:.1%}."
        ],
    )


def target_chart(frame, spec):
    from .schema import ChartSpec

    target = spec.target
    category = column_kind(frame[target]) in {"cat", "bool"} or (
        column_kind(frame[target]) == "num"
        and frame[target].nunique() <= 12
        and len(frame[target].dropna()) > 0
        and pd.api.types.is_integer_dtype(frame[target].dtype)
    )
    kind, feature = spec.chart, spec.columns.get("x")
    if kind in {"target_distribution", "target_imbalance"}:
        if category:
            result = categorical(
                frame, ChartSpec(chart="percentage" if kind == "target_imbalance" else "count", columns={"x": target})
            )
        elif kind == "target_imbalance":
            raise ValueError("Class imbalance requires a categorical or low-cardinality integer target.")
        else:
            result = distribution(frame, ChartSpec(chart="histogram", columns={"x": target}, bins=spec.bins))
    elif kind == "target_feature":
        if category:
            result = distribution(frame, ChartSpec(chart="group_box", columns={"x": feature, "color": target}))
        else:
            result = relationships(frame, ChartSpec(chart="scatter", columns={"x": feature, "y": target}))
    elif kind == "target_nonlinear":
        if category:
            raise ValueError("Mean response by feature bins requires a continuous numeric target.")
        valid = frame[[feature, target]].dropna()
        buckets = pd.qcut(valid[feature], min(spec.bins, 16), duplicates="drop")
        means = valid.groupby(buckets, observed=True)[target].agg(["mean", "count"])
        rows = means.assign(interval=means.index.astype(str)).to_dict("records")
        result = plot([line(means.index.astype(str).tolist(), means["mean"].to_numpy(), "Mean target")], rows)
    elif kind == "target_category":
        if category:
            raise ValueError("Grouped target distributions require a continuous numeric target.")
        result = distribution(
            frame, ChartSpec(chart="group_box", columns={"x": target, "color": spec.columns["color"]})
        )
    elif kind == "target_skew":
        if category:
            raise ValueError("Skew and transformation analysis requires a continuous numeric target.")
        view = frame.assign(eda_signed_log=np.sign(numeric(frame[target])) * np.log1p(numeric(frame[target]).abs()))
        result = distribution(
            view, ChartSpec(chart="histogram", columns={"x": target}, features=["eda_signed_log"], bins=spec.bins)
        )
        result["notes"].append(
            f"Original skewness: {numeric(frame[target]).skew():.3f}. Signed log uses sign(x) × log(1 + |x|)."
        )
    elif kind in {"target_missing", "target_outliers", "target_test"}:
        if not category:
            raise ValueError("Class-based comparisons require a categorical or low-cardinality integer target.")
        names = spec.features or [name for name in frame if name not in {target, ROW}][:15]
        if kind == "target_test":
            result = hypothesis_chart(frame, ChartSpec(chart="hypothesis", columns={"x": feature, "color": target}))
        else:
            rows = []
            tags = capped_categories(frame[target])
            flags = None
            if kind == "target_outliers":
                subset, _, flagged, _ = anomaly_result(frame, [feature], spec)
                flags = pd.Series(flagged, index=subset.index)
                names = [feature]
            if not names:
                raise ValueError("Select at least one feature alongside the target.")
            for name in names:
                rates = (flags if flags is not None else frame[name].isna()).groupby(tags, observed=True).mean()
                rows.extend({"feature": name, "class": label, "rate": value} for label, value in rates.items())
            result = plot(
                [
                    trace(
                        "bar",
                        x=[row["class"] for row in rows if row["feature"] == name],
                        y=[row["rate"] for row in rows if row["feature"] == name],
                        name=name,
                    )
                    for name in names
                ],
                rows,
                layout={"barmode": "group", "yaxis": {"tickformat": ".0%"}},
            )
    else:
        names = spec.features or [name for name in frame if name not in {ROW, target}][:18]
        subset = sampled(frame, HEAVY_LIMIT)
        rows = []
        for name in names:
            if name == target or column_kind(subset[name]) == "time":
                continue
            kind_ = column_kind(subset[name])
            method = (
                "mutual_information"
                if kind == "target_mi"
                else (
                    "cramers"
                    if category and kind_ in {"cat", "bool"}
                    else "eta"
                    if category or kind_ in {"cat", "bool"}
                    else "pearson"
                )
            )
            left = subset[target].astype("string") if category else subset[target]
            value = associate(left, subset[name], method)
            if np.isfinite(value):
                rows.append({"feature": name, "method": method, "score": value})
        if not rows:
            raise ValueError("No compatible associations were available.")
        rows.sort(key=lambda row: abs(row["score"]), reverse=True)
        result = plot(
            [
                trace(
                    "bar",
                    y=[row["feature"] for row in rows[::-1]],
                    x=[row["score"] for row in rows[::-1]],
                    orientation="h",
                )
            ],
            rows,
            sample={"shown": len(subset), "total": len(frame), "method": "Deterministic sample, seed 42"}
            if len(subset) < len(frame)
            else None,
            notes=["Coefficients from different association measures have different interpretations."],
        )
    result["notes"].append(
        "This view is exploratory. Base modeling decisions on training partitions when using held-out evaluation."
    )
    return result
