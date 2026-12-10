# EDA Studio

EDA Studio profiles immutable dataset versions, builds visualizations and dashboards, and inspects stored model evaluations.

![Price and OHLC analysis](screenshots/eda-price-analysis.png)

## Workflow

1. Upload a CSV, TSV, spreadsheet or Parquet file in **Datasets**, then choose **Open in EDA Studio**. Use the header to choose a specific dataset version.
2. Open **Overview** to inspect missingness, invalid values, duplicates, cardinality, quantiles, skew and compatible chart suggestions. Set a target here before opening **Target Analysis**.
3. Choose an analysis tab or search the **Chart Builder**. Assign the required fields and adjust chart options. **Apply** updates the chart. **Run in background** places computation in the worker queue.
4. Set workspace and chart-level filters. Conditions are combined with AND. Use Plotly hover, zoom, pan, reset, interactive legends or fullscreen. On traces carrying source IDs, select a point or an area to inspect rows, apply them as a shared filter or pass them as a draft to **Prepare**.
5. Add, edit, duplicate or remove charts, set chart height and width and reorder the layout. Save the dashboard under **Saved Dashboards**. The saved record pins the dataset version, target, filters and settings across restarts.

Chart controls depend on the analysis. Scatter and bubble charts can display categorical facets and group colors. Bar comparisons can sort categories and normalize to percentage of the aggregate total. The [catalog](VISUALIZATION_CATALOG.md) gives each chart's required and optional inputs.

## Cloud rates, time series and OHLC

| Question | Configuration |
| --- | --- |
| Did a listed cloud rate change? | Use **Price steps** with the effective timestamp and rate. Fix SKU, currency, billing unit and other dimensions before grouping. |
| How do providers and regions compare? | Use **Cloud rates by provider and region**. Map provider, region and rate. Filter to comparable offerings, currency, unit and observation period, then select an aggregation such as median or last. |
| How are market prices and volume moving? | Map timestamp, open, high, low and close to a candlestick or OHLC chart. Include volume when the source records actual volume. |

Native datetime and ISO-like timestamps are recognized automatically. For another text representation, enter a **Timestamp format** such as `%d/%m/%Y` before mapping the time column. Invalid timestamps are omitted and counted. Duplicate timestamps combine according to the selected aggregation or first open, maximum high, minimum low, last close and total volume for OHLC. Charts flag invalid OHLC ranges, negative volume, and effects of resampling. Autocorrelation and seasonal analysis need an evenly spaced series with adequate observations. A cloud price list usually represents irregular quotes, and its rate changes do not represent investment returns.

## Statistical methods

- Numeric summaries omit nonfinite values and report their counts. Sample standard deviations use the degrees-of-freedom correction. Applicable mean confidence intervals use Student t critical values.
- Association methods include Pearson, Spearman, Kendall, point-biserial, Cramér's V, correlation ratio and mutual information. The chart labels its scope and assumptions. Associations support exploratory questions and do not establish causality.
- Hypothesis tests report actual test statistics, sample counts and p-values. The normality scan adjusts across columns with Holm's method. Interpret confidence intervals, effects and p-values with the sampling design.
- IQR, z-score, robust z-score, Isolation Forest and Local Outlier Factor identify potential outliers using distinct criteria. Review flagged rows against measurement units and domain context.
- Simple returns divide current price by prior price and subtract one. Cumulative return compounds successive returns. Drawdown compares the current price with its running peak. Annualized volatility scales the rolling standard deviation of returns by the square root of the periods per year. RSI and ATR use Wilder smoothing.
- Model diagnostics use stored evaluation artifacts or identified refits. Eligible model comparisons use matching evaluation identities. Learning curves refit within training partitions. SHAP uses the selected explanation job. Decision boundaries use a fitted classifier with two numeric features.

## Export

| Format | Contents |
| --- | --- |
| PNG or SVG | Current Plotly view from the toolbar. SVG may embed raster layers for WebGL traces. |
| Chart CSV | Marks, bins, test outputs or computed records for the current chart. This corresponds to the plotted sample if sampled. |
| Source CSV | Filtered source records and projected fields before chart aggregation or sampling. |
| HTML | Portable report with embedded interactive figures, profiles, findings and dataset fingerprint. |
| Jupyter notebook | Frozen profile and figure data with executable Pandas and Plotly display cells. Download the exact source version separately when needed. |
| PDF | Printable profiles, findings, static bars, numeric lines and small heatmaps where supported. Use HTML for other figure types. |
| Summary CSV or JSON | Flattened column profiles or the full dashboard specification. |

Exports identify the exact dataset version through the report or workspace scope. HTML, PDF and the notebook include its artifact SHA-256. Reports include up to eight selected charts and applicable computed summary views.

## Scale and scope

- The backend projects Parquet fields when possible. Profile and whole-table charts can scan the full version. The process-local chart cache keys on immutable version, artifact fingerprint, analysis revision and normalized configuration.
- `LAB_EDA_POINTS` defaults to 3,500 with a range of 300–10,000. `LAB_EDA_HEAVY_ROWS` defaults to 8,000 with a range of 1,000–30,000. These are chart budgets. The configured upload size and row ceilings for the application still apply. `LAB_CACHE_MB` controls the serving process's cache.
- A dashboard can contain 12 charts. A row-selection filter can hold 100 IDs. High-cardinality views group less frequent values. Trace-specific aggregation, interpolation and deterministic sampling are identified where applicable.
- Older classifiers may need a rerun to provide per-class probability charts. The current model engine does not persist regression prediction bounds. EDA can plot a supplied interval using actual lower and upper columns.

## Run on Windows without Docker

Run these commands from the project root in three separate PowerShell windows. If the existing virtual environment is missing, create it first with `py -3.12 -m venv .venv`.

**Window 1 · API**

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
Set-Location backend
..\.venv\Scripts\python.exe -m alembic upgrade head
..\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

**Window 2 · Worker**

```powershell
Set-Location backend
..\.venv\Scripts\python.exe -m app.worker
```

**Window 3 · Frontend**

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev
```

Wait for the database migration before starting the worker, then open [the workspace](http://localhost:3000). For a portable Node.js installation, the PowerShell PATH must include the exact directory containing both `node.exe` and `npm.cmd`.

## Verify locally

First run the API, worker and frontend using [the project setup](../README.md#run-locally). The API and worker must share the same database and storage settings.

```sh
(cd backend && python -m pytest -q)
(cd frontend && npm test)
python scripts/capture_eda_screenshots.py
```

The capture script uses Python Playwright with Chromium and deterministically seeds cloud-rate and market-price data. See the [application gallery](screenshots/README.md#eda-studio).
