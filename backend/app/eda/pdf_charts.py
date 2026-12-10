"""Print-safe static counterparts for the common EDA report traces."""

from math import isfinite

from reportlab.graphics.shapes import Drawing, Line, PolyLine, Rect, String
from reportlab.lib import colors

INK = colors.HexColor("#35274d")
GRID = colors.HexColor("#e7e0ef")
LEFT, BOTTOM, WIDTH, HEIGHT = 87, 33, 310, 120


def finite(value):
    return isinstance(value, (int, float)) and isfinite(value)


def heatmap(traces):
    trace = traces[0]
    x, y, z = (trace.get(key) for key in ("x", "y", "z"))
    if not (x and y and z and len(x) <= 18 and len(y) <= 60):
        return None
    values = [v for row in z for v in row if finite(v)]
    if not values:
        return None
    low, high = min(values), max(values)
    cell_w = WIDTH / len(x)
    cell_h = min(16, HEIGHT / len(y))
    drawing = Drawing(455, cell_h * len(y) + 65)
    for i, row in enumerate(z):
        position = BOTTOM + cell_h * i
        if len(y) <= 14 or i % max(1, len(y) // 10) == 0:
            drawing.add(String(LEFT - 4, position + 2, str(y[i])[:14], fillColor=INK, textAnchor="end", fontSize=7))
        for j, value in enumerate(row):
            intensity = (value - low) / (high - low or 1) if finite(value) else 0
            color = (
                colors.Color(0.94 - 0.53 * intensity, 0.91 - 0.67 * intensity, 0.98 - 0.23 * intensity)
                if finite(value)
                else colors.lightgrey
            )
            drawing.add(Rect(LEFT + cell_w * j, position, cell_w, cell_h, fillColor=color, strokeColor=None))
    for i, label in enumerate(x):
        drawing.add(
            String(
                LEFT + cell_w * (i + 0.5),
                BOTTOM - 10,
                str(label)[: max(3, int(cell_w / 4))],
                fillColor=INK,
                textAnchor="middle",
                fontSize=7,
            )
        )
    drawing.add(String(LEFT, 9, f"Light to dark: {low:.4g} to {high:.4g}", fillColor=INK, fontSize=8))
    return drawing


def axis_drawing(traces, layout):
    if len(traces) != 1:
        return None
    trace = traces[0]
    x, y = trace.get("x"), trace.get("y")
    bars = trace["type"] == "bar"
    if (
        not x
        or not y
        or len(x) != len(y)
        or trace.get("orientation") == "h"
        or trace.get("fill")
        or layout.get("barmode") in {"relative", "stack"}
        or any(layout.get(axis, {}).get("type") == "log" for axis in ("xaxis", "yaxis"))
        or (not bars and (trace["type"] != "scatter" or trace.get("mode") != "lines"))
    ):
        return None
    if bars and len(x) > 100:
        return None
    if len(x) > 1000:
        return None
    values = [v for v in y if finite(v)]
    if not values:
        return None
    if bars:
        values.append(0)
    low, high = min(values), max(values)
    if low == high:
        low, high = low - 1, high + 1
    numeric_x = all(finite(v) for v in x) and min(x) < max(x)
    if numeric_x:
        min_x, max_x = min(x), max(x)
    elif not bars:
        # Explicitly defer irregular time and categorical lines to the interactive report.
        return None
    drawing = Drawing(455, 165)
    color = colors.HexColor("#7953bb")
    point_width = WIDTH / len(x)
    margin = point_width / 2 if bars else 0

    def x_at(i):
        fraction = (x[i] - min_x) / (max_x - min_x) if numeric_x else i / len(x)
        return LEFT + margin + fraction * (WIDTH - (2 * margin if numeric_x else 0))

    def y_at(value):
        return BOTTOM + HEIGHT * (value - low) / (high - low)

    for tick in range(5):
        value = low + (high - low) * tick / 4
        ordinate = y_at(value)
        drawing.add(Line(LEFT, ordinate, LEFT + WIDTH, ordinate, strokeColor=GRID))
        drawing.add(String(LEFT - 4, ordinate - 2, f"{value:.4g}", fillColor=INK, textAnchor="end", fontSize=7))
    if bars:
        baseline = y_at(0)
        for index, value in enumerate(y):
            if finite(value):
                ordinate = y_at(value)
                drawing.add(
                    Rect(
                        x_at(index) - point_width * 0.39,
                        min(baseline, ordinate),
                        point_width * 0.78,
                        abs(ordinate - baseline),
                        fillColor=color,
                        strokeColor=None,
                    )
                )
    else:
        segment = []
        for index, value in enumerate([*y, None]):
            if finite(value):
                segment.append((x_at(index), y_at(value)))
            elif segment:
                if len(segment) > 1:
                    drawing.add(PolyLine(segment, strokeColor=color, strokeWidth=1.4))
                segment = []
    for index in sorted({round((len(x) - 1) * tick / 4) for tick in range(5)}):
        label = f"{x[index]:.4g}" if numeric_x else str(x[index])[:12]
        drawing.add(String(x_at(index), BOTTOM - 11, label, fillColor=INK, textAnchor="middle", fontSize=7))
    return drawing


def pdf_chart(figure):
    traces = figure["data"]
    if len(traces) == 1 and traces[0]["type"] == "heatmap":
        return heatmap(traces)
    return axis_drawing(traces, figure["layout"])
