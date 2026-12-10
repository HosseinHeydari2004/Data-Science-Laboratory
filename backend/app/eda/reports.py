"""Portable HTML, PDF, and notebook reports pinned to a dataset version."""

import html
import io
from itertools import islice

import nbformat as nb

from .. import store
from .engine import build_figure, build_profile, safe_script_json
from .pdf_charts import pdf_chart
from .schema import ChartSpec


def report_contents(board):
    profile = build_profile(board.version, board)
    version = store.get("version", board.version)
    figures, errors = [], []
    for config in islice(board.report_charts(), 8):
        try:
            figures.append(build_figure(board.version, config))
        except (ValueError, TypeError) as exc:
            errors.append(f"{config.title or config.chart}: {exc}")
    if len(board.charts) > 8:
        errors.append("Reports include the first eight charts in dashboard order.")
    if profile["rows"] and profile["types"]["num"]:
        numeric = [column["name"] for column in profile["columns"] if column["kind"] == "num" and column["unique"] > 1]
        basics = []
        if numeric:
            basics.append(("histogram", {"x": numeric[0]}, []))
        if len(numeric) >= 2:
            basics.append(("correlation", {}, numeric[:8]))
        if profile["missing"]:
            basics.append(("missing", {}, []))
        if profile["outliers"] and numeric:
            basics.append(("outlier_frequency", {"x": numeric[0]}, numeric[:8]))
        if board.target:
            basics.append(("target_distribution", {}, []))
        for chart, columns, features in basics:
            try:
                figures.append(
                    build_figure(
                        board.version,
                        ChartSpec(
                            chart=chart, columns=columns, features=features, filters=board.filters, target=board.target
                        ),
                    )
                )
            except ValueError as exc:
                errors.append(f"{chart}: {exc}")
    recommendations = []
    if profile["missing"]:
        recommendations.append("Review missingness patterns before choosing imputation or exclusion.")
    if profile["duplicates"]:
        recommendations.append("Inspect duplicate records and verify the expected row grain before deduplication.")
    if profile["outliers"]:
        recommendations.append(
            "Validate outlier flags against units, domain context and source records before editing."
        )
    if board.target:
        recommendations.append("Use training partitions for target-driven feature selection and modeling decisions.")
    return {
        "name": board.name,
        "version": board.version,
        "fingerprint": version["fingerprint"],
        "target": board.target or None,
        "overview": profile,
        "figures": figures,
        "errors": errors,
        "preparation": recommendations,
    }


def html_report(report):
    from plotly.offline import get_plotlyjs

    def escape(item):
        return html.escape(str(item))

    profile = report["overview"]
    columns = "".join(
        "<tr>"
        + "".join(
            f"<td>{escape(column.get(key, ''))}</td>"
            for key in ("name", "kind", "dtype", "missing", "unique", "infinite", "outliers")
        )
        + "</tr>"
        for column in profile["columns"]
    )
    observations = "".join(
        f"<li>{escape(item)}</li>" for item in [*profile["insights"], *report["preparation"], *report["errors"]]
    )
    figures = "".join(
        f"<h2>{escape(figure['title'])}</h2><div class='plot' id='figure{i}'></div>"
        f"<p>{escape(' '.join(figure['notes']))}</p>"
        for i, figure in enumerate(report["figures"])
    )
    title = escape(report["name"])
    subtitle = escape(f"Version {report['version']} · {report['fingerprint']}")
    details = escape(
        f"{profile['rows']:,} rows · {profile['column_count']} columns · {profile['missing']:,} missing · {profile['duplicates']:,} duplicate rows"
    )
    payload = safe_script_json(report["figures"])
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
body{{font:16px/1.6 system-ui;max-width:1150px;margin:30px auto;padding:0 18px;color:#211735;background:#fbf9ff}}
table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:8px;border-bottom:1px solid #e0d8ef;text-align:left}}
.plot{{min-height:360px}}p{{overflow-wrap:anywhere}}
</style><main><h1>{title}</h1><p>{subtitle}</p><p>{details}</p><p>Target · {escape(report["target"] or "Not selected")}</p>
<h2>Column profiles</h2><table><thead><tr><th>Column</th><th>Detected type</th><th>Storage type</th><th>Missing</th>
<th>Unique</th><th>Infinite</th><th>Outliers</th></tr></thead><tbody>{columns}</tbody></table>
<h2>Findings and preparation</h2><ul>{observations}</ul>{figures}</main>
<script>{get_plotlyjs()}</script><script>const figures={payload};
figures.forEach((f,i)=>Plotly.newPlot('figure'+i,f.data,{{height:360,...f.layout}},{{responsive:true,displaylogo:false}}));
</script></html>""".encode()


def notebook_report(report):
    # The report is self-contained. Exact source data can be exported as Parquet from the same dataset version.
    document = nb.v4.new_notebook(
        cells=[
            nb.v4.new_markdown_cell(
                f"# EDA report\n\nDataset version `{report['version']}`\n\nArtifact SHA-256 `{report['fingerprint']}`"
            ),
            nb.v4.new_code_cell(
                "import json\nimport pandas as pd\nimport plotly.graph_objects as go\n\n"
                f"report = json.loads({safe_script_json(report)!r})\n"
                "profile = report['overview']\n"
                "display(pd.DataFrame(profile['columns']))\n"
                "display(pd.Series(profile['insights'], name='Exploratory findings'))"
            ),
            nb.v4.new_code_cell(
                "for record in report['figures']:\n"
                "    if record['notes']:\n        print(' '.join(record['notes']))\n"
                "    go.Figure(data=record['data'], layout={**record['layout'], 'title': record['title']}).show()\n"
                "for explanation in report['errors']:\n    print(explanation)"
            ),
        ]
    )
    nb.validate(document)
    return nb.writes(document).encode()


def pdf_report(report):
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    output = io.BytesIO()
    styles = getSampleStyleSheet()

    def text(value, style="BodyText"):
        return Paragraph(html.escape(str(value)), styles[style])

    profile = report["overview"]
    parts = [
        text(report["name"], "Title"),
        text(f"Dataset version {report['version']}"),
        text(report["fingerprint"]),
        text(
            f"{profile['rows']:,} rows, {profile['column_count']} columns, {profile['missing']:,} missing, "
            f"{profile['duplicates']:,} duplicate rows"
        ),
        text(f"Target: {report['target'] or 'Not selected'}"),
        text("Column profiles", "Heading2"),
    ]
    fields = ("name", "kind", "missing", "unique", "outliers", "infinite")
    grid = Table(
        [
            ["Column", "Type", "Missing", "Unique", "Outliers", "Infinite"],
            *[[text(col[key]) for key in fields] for col in profile["columns"]],
        ],
        colWidths=[190, 58, 59, 59, 57, 57],
        repeatRows=1,
    )
    grid.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ddfa")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.grey),
            ]
        )
    )
    parts.extend([grid, Spacer(1, 12), text("Findings and preparation", "Heading2")])
    parts.extend(text(item) for item in [*profile["insights"], *report["preparation"], *report["errors"]])
    parts.append(text("Chart findings", "Heading2"))
    for figure in report["figures"]:
        parts.append(text(figure["title"], "Heading3"))
        parts.append(text(f"{figure['filtered_rows']:,} filtered rows, {figure['chart_records']:,} chart records."))
        drawing = pdf_chart(figure)
        if drawing:
            parts.append(drawing)
        else:
            parts.append(text("See the HTML report for this figure and its interactive controls."))
        parts.extend(text(note) for note in figure["notes"])
    SimpleDocTemplate(output, title=report["name"], leftMargin=44, rightMargin=44).build(parts)
    return output.getvalue()
