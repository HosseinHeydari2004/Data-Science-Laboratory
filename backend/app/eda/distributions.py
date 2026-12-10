"""Distributions, categorical comparisons, and pairwise numerical charts."""

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from .core import (
    POINT_LIMIT,
    capped_categories,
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
    trace,
)


def distribution(frame, spec):
    name = spec.columns["x"]
    kind = spec.chart.removeprefix("group_")
    if kind in {"mean", "median", "error"}:
        rows = []
        for label, segment in groups(frame, spec):
            summary = statistical_summary(segment[name])
            if summary["count"]:
                rows.append({"category": label, **summary})
        if not rows:
            raise ValueError("No finite observations remain.")
        metric = "median" if kind == "median" else "mean"
        extra = {}
        if kind == "error":
            extra["error_y"] = {"type": "data", "array": [item["mean_ci_upper"] - item["mean"] for item in rows]}
        return plot(
            [trace("bar", x=[item["category"] for item in rows], y=[item[metric] for item in rows], **extra)], rows
        )

    names = list(dict.fromkeys([name, *spec.features]))
    if len(names) > 8:
        raise ValueError("Compare at most eight distributions at a time.")
    series = []
    for column in names:
        for label, segment in groups(frame, spec):
            values = numeric(segment[column]).dropna()
            if kind == "log_distribution":
                values = np.log(values[values > 0])
            if len(values):
                series.append((f"{column} · {label}" if label else column, segment, values))
    if not series:
        raise ValueError("No finite compatible observations remain.")
    if kind == "describe":
        summaries = [{"series": label, **statistical_summary(values)} for label, _, values in series]
        return plot([table(summaries)], summaries)
    limit = max(120, POINT_LIMIT // len(series))
    chart_rows, traces = [], []
    displayed = 0
    total = sum(len(values) for _, _, values in series)
    histograms = {"histogram", "density", "frequency", "normal", "log_distribution"}
    common_edges = None
    if kind in histograms:
        bounds = [min(value.min() for _, _, value in series), max(value.max() for _, _, value in series)]
        common_edges = np.histogram_bin_edges(bounds, bins=spec.bins)
    uses_sample = kind not in histograms
    for label, segment, values in series:
        show = values.sample(limit, random_state=42).sort_index() if uses_sample and len(values) > limit else values
        displayed += len(show)
        if kind in histograms:
            counts, edges = np.histogram(values, bins=common_edges)
            width = np.diff(edges)
            centers = edges[:-1] + width / 2
            y = counts / (len(values) * width) if kind in {"density", "normal"} else counts
            if kind == "frequency":
                traces.append(line(centers, y, label))
            else:
                traces.append(trace("bar", x=centers, y=y, width=width, opacity=0.74, name=label))
            chart_rows.extend(
                {"series": label, "left": a, "right": b, "count": c, "height": d}
                for a, b, c, d in zip(edges[:-1], edges[1:], counts, y, strict=True)
            )
            if kind == "normal" and values.std() > 0:
                fitted = stats.norm.pdf(centers, values.mean(), values.std())
                traces.append(line(centers, fitted, label + " · normal"))
                chart_rows.extend(
                    {"series": label + " · normal", "value": x, "height": y_value}
                    for x, y_value in zip(centers, fitted, strict=True)
                )
            continue
        if kind == "kde":
            ordered = np.sort(show)
            if len(show) < 2 or ordered[0] == ordered[-1]:
                raise ValueError("Kernel density requires at least two nonidentical observations per series.")
            ticks = np.linspace(ordered[0], ordered[-1], 120)
            density = stats.gaussian_kde(ordered)(ticks)
            traces.append(line(ticks, density, label, fill="tozeroy"))
            chart_rows.extend({"series": label, "value": x, "density": y} for x, y in zip(ticks, density, strict=True))
        elif kind in {"ecdf", "cumulative_frequency"}:
            ordered, counts = np.unique(values, return_counts=True)
            cumulative = counts.cumsum()
            coverage = np.unique(np.linspace(0, len(ordered) - 1, min(len(ordered), limit), dtype=int))
            displayed += len(coverage) - len(show)
            denominator = len(values) if kind == "ecdf" else 1
            traces.append(line(ordered[coverage], cumulative[coverage] / denominator, label, line={"shape": "hv"}))
            chart_rows.extend(
                {"series": label, "value": x, "cumulative": y / denominator}
                for x, y in zip(ordered, cumulative, strict=True)
            )
        elif kind == "qq":
            if len(show) < 3:
                raise ValueError("A Q–Q comparison needs at least three observations per series.")
            (expected, observed), (slope, bias, _) = stats.probplot(show.to_numpy(), dist="norm")
            traces.extend(
                [
                    points(expected, observed, label),
                    line(expected[[0, -1]], slope * expected[[0, -1]] + bias, label + " reference"),
                ]
            )
            chart_rows.extend(
                {"series": label, "normal_quantile": x, "observed": y} for x, y in zip(expected, observed, strict=True)
            )
        else:
            selected = segment.loc[show.index]
            ids = point_ids(selected)
            if kind in {"box", "violin", "raincloud"}:
                if kind != "box":
                    traces.append(
                        trace(
                            "violin",
                            x=[label] * len(show),
                            y=show.to_numpy(),
                            name=label,
                            box={"visible": kind == "raincloud"},
                            points="all" if kind == "raincloud" else False,
                            jitter=0.18,
                            side="positive" if kind == "raincloud" else "both",
                            customdata=ids,
                        )
                    )
                else:
                    traces.append(
                        trace(
                            "box",
                            x=[label] * len(show),
                            y=show.to_numpy(),
                            name=label,
                            boxpoints="outliers",
                            customdata=ids,
                        )
                    )
            elif kind in {"strip", "swarm"}:
                index = len(traces)
                if kind == "swarm":
                    indexes = np.histogram_bin_edges(show, bins=max(5, min(spec.bins, 40)))
                    bins = np.digitize(show, indexes)
                    offsets = pd.Series(bins).groupby(bins).cumcount().to_numpy()
                    sizes = pd.Series(bins).groupby(bins).transform("size").to_numpy()
                    jitter = np.divide(offsets - (sizes - 1) / 2, np.maximum(sizes, 2)) * 0.7
                else:
                    jitter = np.random.default_rng(42).uniform(-0.28, 0.28, len(show))
                traces.append(points(index + jitter, show.to_numpy(), label, customdata=ids))
            else:
                traces.append(
                    points(
                        show.to_numpy(),
                        [len(traces)] * len(show),
                        label,
                        marker={"symbol": "line-ns-open", "size": 12},
                        customdata=ids,
                    )
                )
            chart_rows.extend({"series": label, "sample_id": rid, "value": x} for rid, x in zip(ids, show, strict=True))
    if kind == "rug":
        axes = {"yaxis": {"tickvals": list(range(len(series))), "ticktext": [item[0] for item in series]}}
    elif kind in {"strip", "swarm"}:
        axes = {"xaxis": {"tickvals": list(range(len(series))), "ticktext": [item[0] for item in series]}}
    else:
        axes = {}
    note = (
        ["Cumulative curves use all finite observations; the canvas may show a subset of unique breakpoints."]
        if kind in {"ecdf", "cumulative_frequency"}
        else []
    )
    info = None
    if uses_sample and kind not in {"ecdf", "cumulative_frequency"} and displayed < total:
        info = {"shown": displayed, "total": total, "method": "Deterministic sample, seed 42"}
    return plot(traces, chart_rows, sample=info, layout={"barmode": "overlay", **axes}, notes=note)


def categorical(frame, spec):
    kind = spec.chart
    a, b, y = (spec.columns.get(key) for key in ("x", "color", "y"))
    work = pd.DataFrame({"category": capped_categories(frame[a])})
    if b:
        work["group"] = capped_categories(frame[b])
    if y:
        work["value"] = numeric(frame[y])
    keys = ["category"] + (["group"] if b else [])
    aggregate = spec.aggregation
    if kind in {"count", "percentage", "pareto", "contingency", "mosaic", "category_heatmap", "percent_stack"}:
        aggregate = "count"
    if y and aggregate != "count":
        values = work.groupby(keys, observed=True, sort=False)["value"].agg(aggregate).rename("value")
    else:
        values = work.groupby(keys, observed=True, sort=False).size().rename("value")
    measured = values.dropna().reset_index()
    if measured.empty:
        raise ValueError("No categories remain after filtering.")
    totals = measured.groupby("category", sort=False)["value"].sum()
    totals = totals.sort_index() if spec.sort == "label_asc" else totals.sort_values(ascending=spec.sort == "value_asc")
    labels = totals.index.tolist()
    total = totals.sum()
    rows = measured.to_dict("records")
    for row in rows:
        row["overall_percent"] = 100 * row["value"] / total if total else None
    normalize_values = spec.normalization == "percent" and kind in {
        "bar",
        "horizontal_bar",
        "count",
        "grouped_bar",
        "stacked_bar",
    }
    if (kind in {"pie", "donut", "treemap", "sunburst", "waffle", "mosaic", "percent_stack"} or normalize_values) and (
        total <= 0 or (measured.value < 0).any()
    ):
        raise ValueError("Composition charts need nonnegative values and a positive total.")
    if normalize_values:
        measured["value"] = 100 * measured["value"] / total
        totals = 100 * totals / total
    percent_axis = {"title": "% of aggregate total"} if normalize_values else {}
    if kind in {"contingency", "category_heatmap", "mosaic", "grouped_bar", "stacked_bar", "percent_stack"}:
        matrix = measured.pivot_table(index="group", columns="category", values="value", fill_value=0, observed=True)
        matrix = matrix.reindex(columns=labels)
        if kind == "contingency":
            return plot([table(matrix.reset_index())], rows)
        if kind == "category_heatmap":
            return plot([heat(labels, matrix.index.tolist(), matrix.to_numpy(), colorscale="Viridis")], rows)
        if kind == "mosaic":
            widths = matrix.sum(axis=0).to_numpy() / total
            positions = widths.cumsum() - widths / 2
            traces = [
                trace(
                    "bar",
                    x=positions,
                    y=matrix.loc[group].to_numpy() / matrix.sum(axis=0).to_numpy(),
                    width=widths,
                    name=str(group),
                )
                for group in matrix.index
            ]
            return plot(
                traces,
                rows,
                layout={
                    "barmode": "stack",
                    "bargap": 0,
                    "xaxis": {"tickvals": positions, "ticktext": labels},
                    "yaxis": {"tickformat": ".0%"},
                },
            )
        if kind == "percent_stack":
            matrix = matrix.divide(matrix.sum(axis=0).replace(0, np.nan), axis=1).fillna(0) * 100
            for row in rows:
                row["within_category_percent"] = matrix.loc[row["group"], row["category"]]
        return plot(
            [trace("bar", x=labels, y=matrix.loc[group].to_numpy(), name=str(group)) for group in matrix.index],
            rows,
            layout={"barmode": "group" if kind == "grouped_bar" else "stack", "yaxis": percent_axis},
        )
    if kind in {"pie", "donut"}:
        return plot([trace("pie", labels=labels, values=totals.to_numpy(), hole=0.48 if kind == "donut" else 0)], rows)
    if kind in {"treemap", "sunburst"}:
        nodes = [
            {"id": f"category:{i}", "label": label, "parent": "", "value": totals[label]}
            for i, label in enumerate(labels)
        ]
        if b:
            label_ids = {node["label"]: node["id"] for node in nodes}
            nodes.extend(
                {"id": f"leaf:{i}", "label": row["group"], "parent": label_ids[row["category"]], "value": row["value"]}
                for i, row in enumerate(rows)
            )
        return plot(
            [
                trace(
                    kind,
                    ids=[n["id"] for n in nodes],
                    labels=[n["label"] for n in nodes],
                    parents=[n["parent"] for n in nodes],
                    values=[n["value"] for n in nodes],
                    branchvalues="total",
                )
            ],
            rows,
        )
    if kind == "waffle":
        tiles = totals.to_numpy() / total * 100
        counts = np.floor(tiles).astype(int)
        counts[np.argsort(-(tiles - counts))[: 100 - counts.sum()]] += 1
        traces, offset = [], 0
        for label, count in zip(labels, counts, strict=True):
            cells = np.arange(offset, offset + count)
            traces.append(points(cells % 10, 9 - cells // 10, label, marker={"symbol": "square", "size": 15}))
            offset += count
        return plot(
            traces,
            rows,
            layout={"xaxis": {"visible": False}, "yaxis": {"visible": False, "scaleanchor": "x"}},
            notes=["Tiles use largest-remainder rounding. CSV contains the underlying category totals."],
        )
    if kind == "pareto":
        percent = 100 * totals.cumsum() / total
        rows = [{"category": label, "count": totals[label], "cumulative_percent": percent[label]} for label in labels]
        return plot(
            [
                trace("bar", x=labels, y=totals.to_numpy(), name="Count"),
                line(labels, percent.to_numpy(), "Cumulative %", yaxis="y2"),
            ],
            rows,
            layout={"yaxis2": {"overlaying": "y", "side": "right", "range": [0, 105]}},
        )
    if kind == "percentage":
        percentages = 100 * totals / total
        return plot([trace("bar", x=labels, y=percentages.to_numpy())], rows)
    if kind == "horizontal_bar":
        return plot(
            [trace("bar", x=totals.to_numpy(), y=labels, orientation="h")], rows, layout={"xaxis": percent_axis}
        )
    return plot([trace("bar", x=labels, y=totals.to_numpy())], rows, layout={"yaxis": percent_axis})


def hex_counts(x, y, bins):
    """Round continuous axial coordinates to the nearest regular hex center."""
    x0, y0 = x.min(), y.min()
    sx = (x.max() - x0) / max(bins - 1, 1) or 1
    sy = (y.max() - y0) / max(bins - 1, 1) or 1
    r = (y - y0) / sy
    q = (x - x0) / sx - r / 2
    v = -q - r
    rounded = np.rint([q, r, v]).astype(int)
    error = np.argmax(np.abs(rounded - [q, r, v]), axis=0)
    for axis in range(3):
        take = error == axis
        rounded[axis, take] = -rounded[(axis + 1) % 3, take] - rounded[(axis + 2) % 3, take]
    cells, counts = np.unique(rounded[:2].T, return_counts=True, axis=0)
    return (cells[:, 0] + cells[:, 1] / 2) * sx + x0, cells[:, 1] * sy + y0, counts


def relationships(frame, spec):
    roles = spec.columns
    x_name, y_name = roles["x"], roles["y"]
    x, y = numeric(frame[x_name]), numeric(frame[y_name])
    valid = frame.loc[x.notna() & y.notna()]
    if valid.empty:
        raise ValueError("Select columns with at least one paired finite observation.")
    x, y = x.loc[valid.index].to_numpy(), y.loc[valid.index].to_numpy()
    if spec.chart == "hexbin":
        a, b, count = hex_counts(x, y, spec.bins)
        rows = [{"x": p, "y": q, "count": n} for p, q, n in zip(a, b, count, strict=True)]
        return plot(
            [
                trace(
                    "scatter",
                    mode="markers",
                    x=a,
                    y=b,
                    marker={
                        "symbol": "hexagon",
                        "color": count,
                        "colorscale": "Viridis",
                        "showscale": True,
                        "size": 13,
                    },
                    customdata=count,
                    hovertemplate="x %{x}<br>y %{y}<br>Count %{customdata}<extra></extra>",
                )
            ],
            rows,
        )
    if spec.chart in {"density2d", "contour"}:
        counts, xedges, yedges = np.histogram2d(x, y, bins=spec.bins)
        centers = [(edge[1:] + edge[:-1]) / 2 for edge in (xedges, yedges)]
        output = counts.T if spec.chart == "density2d" else ndimage.gaussian_filter(counts.T, sigma=1)
        rows = [
            {
                "x_left": xedges[i],
                "x_right": xedges[i + 1],
                "y_left": yedges[j],
                "y_right": yedges[j + 1],
                "count": counts[i, j],
            }
            for i, j in np.ndindex(counts.shape)
        ]
        return plot(
            [
                trace(
                    "heatmap" if spec.chart == "density2d" else "contour",
                    x=centers[0],
                    y=centers[1],
                    z=output,
                    colorscale="Viridis",
                )
            ],
            rows,
            notes=["The contour is smoothed. The CSV contains original bin counts."] if spec.chart == "contour" else [],
        )
    display = sampled(valid)
    if "facet" in roles:
        return facet_scatter(display, valid, spec)
    traces, rows = [], []
    markers = ["circle", "diamond", "square", "cross", "x", "triangle-up"]
    for label, group in groups(display, spec):
        a, b = numeric(group[x_name]).to_numpy(), numeric(group[y_name]).to_numpy()
        marker = {"opacity": 0.76}
        if "size" in roles:
            sizes = numeric(group[roles["size"]]).fillna(0).clip(lower=0).to_numpy()
            marker.update(size=sizes, sizemode="area", sizeref=max(float(np.max(sizes)), 1) / 400, sizemin=3)
        if "symbol" in roles:
            marker["symbol"] = [markers[code % len(markers)] for code in pd.factorize(group[roles["symbol"]])[0]]
        ids = point_ids(group)
        traces.append(points(a, b, label or y_name, marker=marker, customdata=ids))
        rows.extend({"sample_id": rid, "x": p, "y": q, "group": label} for rid, p, q in zip(ids, a, b, strict=True))
    axes = {}
    if spec.chart == "regression" or spec.trend:
        if len(x) < 2 or np.unique(x).size < 2:
            raise ValueError("A linear trend needs at least two distinct x values.")
        result = stats.linregress(x, y)
        bounds = np.array([x.min(), x.max()])
        traces.append(line(bounds, result.intercept + result.slope * bounds, f"Linear fit · R² {result.rvalue**2:.3f}"))
    if spec.chart == "joint":
        for values, orientation, axis in ((x, "v", "y2"), (y, "h", "x2")):
            count, edges = np.histogram(values, bins=spec.bins)
            traces.append(
                trace(
                    "bar",
                    **(
                        {"x": (edges[1:] + edges[:-1]) / 2, "y": count, "yaxis": axis}
                        if orientation == "v"
                        else {"y": (edges[1:] + edges[:-1]) / 2, "x": count, "xaxis": axis}
                    ),
                    orientation=orientation,
                )
            )
        axes = {
            "xaxis": {"domain": [0, 0.82]},
            "yaxis": {"domain": [0, 0.79]},
            "xaxis2": {"domain": [0.84, 1]},
            "yaxis2": {"domain": [0.81, 1]},
            "showlegend": False,
        }
    info = (
        {"shown": len(display), "total": len(valid), "method": "Deterministic sample, seed 42"}
        if len(display) < len(valid)
        else None
    )
    return plot(traces, rows, layout=axes, sample=info)


def facet_scatter(display, valid, spec):
    facets = capped_categories(valid[spec.columns["facet"]], limit=5)
    panels = list(display.groupby(facets, observed=True, sort=True))
    traces, records, annotations = [], [], []
    roles = {role: name for role, name in spec.columns.items() if role != "facet"}
    child = spec.model_copy(update={"columns": roles})
    for index, (label, segment) in enumerate(panels):
        suffix = str(index + 1) if index else ""
        panel = child if segment[roles["x"]].nunique() > 1 else child.model_copy(update={"trend": False})
        result = relationships(segment, panel)
        for trace_ in result["data"]:
            traces.append({**trace_, "xaxis": f"x{suffix}", "yaxis": f"y{suffix}", "showlegend": index == 0})
        records.extend({**record, "facet": label} for record in result["data_rows"])
        annotations.append(
            {
                "text": label,
                "xref": f"x{suffix} domain",
                "yref": f"y{suffix} domain",
                "x": 0.5,
                "y": 1,
                "yanchor": "bottom",
                "showarrow": False,
            }
        )
    return plot(
        traces,
        records,
        layout={
            "grid": {"rows": (len(panels) + 1) // 2, "columns": min(2, len(panels)), "pattern": "independent"},
            "annotations": annotations,
        },
        notes=[
            "Facets show the five largest categories and combine remaining categories. Trend lines use the displayed points."
        ],
        sample={"shown": len(display), "total": len(valid), "method": "Deterministic sample, seed 42"}
        if len(display) < len(valid)
        else None,
    )
