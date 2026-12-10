# Add EDA Studio and versioned visualization dashboards

## Summary

- Add EDA Studio to the existing workflow and link dataset versions directly into it.
- Add 156 data charts covering profiling, distributions, relationships, association, missing values, anomalies, hypothesis testing, targets, time series, cloud pricing and OHLC. Build these from the selected data and filters.
- Add a chart builder, source-row inspection, draft handoff to Prepare and saved dashboards with editable layouts.
- Add model diagnostics from stored evaluation and explanation artifacts, alongside bounded worker analysis.
- Export PNG, SVG, chart and source CSV, HTML, PDF, notebook and dashboard configuration files.
- Add reproducible capture instructions and a chart catalog. Preserve the legacy Streamlit guide under docs and resolve the conflicting README text.

## Verification

- 18 backend tests passed; all 156 registered data figures were created and validated against the Plotly schema.
- The 25,000-row scatter test confirmed repeatable, bounded point payloads.
- Two Playwright end-to-end tests passed against the running production build, backend, migrated SQLite database and worker. They cover the EDA route and the existing upload, prepare, train, compare, ablate, register and predict flow.
- Backend lint and format, migration check, frontend lint and format, TypeScript and production build passed.

## Screenshots

These captures come from the running application with deterministic synthetic datasets.

![Overview and automatic recommendations](https://raw.githubusercontent.com/HosseinHeydari2004/Data-Science-Laboratory/refs/heads/feat/eda-studio/docs/screenshots/eda-overview.png)

![Chart Builder and source-row inspection](https://raw.githubusercontent.com/HosseinHeydari2004/Data-Science-Laboratory/refs/heads/feat/eda-studio/docs/screenshots/eda-chart-builder.png)

![OHLC price analysis](https://raw.githubusercontent.com/HosseinHeydari2004/Data-Science-Laboratory/refs/heads/feat/eda-studio/docs/screenshots/eda-price-analysis.png)

![Saved Dashboard in light mode](https://raw.githubusercontent.com/HosseinHeydari2004/Data-Science-Laboratory/refs/heads/feat/eda-studio/docs/screenshots/eda-dashboard-light.png)

## Scope

PDF embeds supported static charts and refers to the HTML report for other figures. Older classifier runs may need retraining to produce per-class diagnostics, and trained regressors do not currently store prediction bounds. See docs/EDA_STUDIO.md for method details, dataset limits and Windows commands.
