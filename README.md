# ML Lablator

**A local machine learning workspace for tabular data, from exploratory analysis to reproducible experiments.**

[![Quality checks](https://github.com/HosseinHeydari2004/Data-Science-Laboratory/actions/workflows/quality.yml/badge.svg)](https://github.com/HosseinHeydari2004/Data-Science-Laboratory/actions/workflows/quality.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Node.js 24](https://img.shields.io/badge/Node.js-24-339933?logo=node.js&logoColor=white)](https://nodejs.org/en/download)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/UI-Next.js-000000?logo=next.js&logoColor=white)](https://nextjs.org/)
[![EDA charts](https://img.shields.io/badge/EDA-156%20data%20charts-6D4AFF)](docs/VISUALIZATION_CATALOG.md)

[Windows without Docker](#windows-powershell-without-docker) · [macOS and Linux](#macos-and-linux-without-docker) · [Docker Compose](#docker-compose) · [Troubleshooting](#troubleshooting)

![EDA Studio overview with dataset profiling and chart recommendations](docs/screenshots/eda-overview.png)

## What you can do

| Workspace | What it does |
| --- | --- |
| **Datasets and Prepare** | Import CSV, TSV, Excel or Parquet, inspect rows, and apply preparation recipes to create immutable dataset versions. |
| **EDA Studio** | Profile a dataset, investigate missing data and outliers, run statistical tests, and analyze relationships, time series, cloud rates or OHLC data. Build and save dashboards with shared filters and inspect the source rows behind supported chart marks. |
| **Train and Experiments** | Fit classification and regression pipelines with holdout, cross-validation, grouped or temporal splits. Compare compatible runs, inspect prediction errors and run Optuna searches. |
| **Clustering and Ablation Lab** | Explore clusters and dimensionality reductions. Compare a baseline with variants that change one factor and share the same evaluation split. |
| **Explainability, Model Registry and Predict** | Inspect SHAP explanations, register trained models, and run single or batch predictions. |

EDA exports include PNG, SVG, chart and source CSV, HTML reports, printable PDF summaries, Jupyter notebooks and dashboard JSON. Exported reports pin the dataset version. See the [EDA guide](docs/EDA_STUDIO.md) for supported PDF figures and the [gallery](docs/screenshots/README.md#eda-studio) for dashboard and price-analysis screenshots.

## Run locally

Start from the project snapshot that includes EDA Studio and contains the `backend/` and `frontend/` directories. If you received the source ZIP, extract it first and open the extracted project folder.

The local setup uses **Python 3.12**, **Node.js 24 with npm**, and SQLite by default. Run the API, the Worker for jobs such as training, and the frontend in separate terminals. Keep all three running while the application is open.

### Windows PowerShell without Docker

Open each PowerShell window at the **project root**, where `backend` and `frontend` are next to each other. The commands use the virtual environment's Python directly, so PowerShell activation is optional.

**Window 1 — install the backend, migrate the database and start the API**

```powershell
py -3.12 --version
if (-not (Test-Path .\.venv\Scripts\python.exe)) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
Set-Location .\backend
..\.venv\Scripts\python.exe -m alembic upgrade head
..\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Wait until Uvicorn reports `Application startup complete`. Run the migration again after updating the project and before restarting the Worker.

**Window 2 — start the Worker**

```powershell
Set-Location .\backend
..\.venv\Scripts\python.exe -m app.worker
```

**Window 3 — install and start the frontend**

```powershell
node --version
npm.cmd --version
Set-Location .\frontend
npm.cmd ci
npm.cmd run dev
```

If you use a portable Node.js ZIP and the version checks fail, add the **folder containing `node.exe` and `npm.cmd`** to the current PowerShell session. Replace the example path with your extracted directory, then rerun the frontend commands from the root.

```powershell
$env:Path = "D:\Tools\node-v24-win-x64;$env:Path"
```

Once dependencies are installed, later runs can skip `npm.cmd ci` until the dependencies change.

### macOS and Linux without Docker

Start each terminal at the project root.

**Terminal 1 — API and database migration**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
cd backend
../.venv/bin/python -m alembic upgrade head
../.venv/bin/python -m uvicorn app.main:app --port 8000
```

**Terminal 2 — Worker**, after API startup

```bash
cd backend
../.venv/bin/python -m app.worker
```

**Terminal 3 — frontend**

```bash
node --version
npm --version
cd frontend
npm ci
npm run dev
```

### Docker Compose

With Docker and the Compose plugin installed, run this from the project root:

```bash
docker compose up --build
```

Compose migrates the database before starting the Worker. The workspace volume holds the default database and artifacts across restarts. To stop the services while retaining that volume, run `docker compose down`.

### Open the app and run a first analysis

| Service | URL |
| --- | --- |
| Workspace | [localhost:3000](http://localhost:3000) |
| API documentation | [localhost:8000/docs](http://localhost:8000/docs) |
| API health check | [localhost:8000/api/v1/health](http://localhost:8000/api/v1/health) |

1. Upload a file from **Datasets** and select **Open in EDA Studio**.
2. Explore **Overview**, choose a chart and apply a filter or select a target. Save your layout in **Saved Dashboards**.
3. Open **Prepare** to create a cleaned dataset version. Open **Train** to select features, a model and an evaluation split.
4. Use **Experiments** to compare results or **EDA Report** in EDA Studio to export the analysis.

To generate deterministic demo CSVs on Windows, run the following from the project root. On macOS or Linux, use `.venv/bin/python examples/generate.py ./samples`.

```powershell
.\.venv\Scripts\python.exe .\examples\generate.py .\samples
```

## Data and configuration

Start the API and Worker from `backend/` so they use the same default SQLite file at `backend/storage/lab.db`. If you set a custom database or storage path, use the same values for the API, migration command and Worker. Keep the storage directory with the database when moving a workspace because it also contains dataset and model artifacts.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LAB_STORAGE` | `storage` relative to the backend working directory | Stores datasets, models and the default SQLite database |
| `LAB_DATABASE_URL` | SQLite under `LAB_STORAGE` | Optionally accepts a PostgreSQL URL such as `postgresql+psycopg://user:password@host/database` |
| `LAB_API_URL` | `http://127.0.0.1:8000` for native runs | Backend target for Next.js. Set it before starting or building the frontend if the API address changes. |
| `LAB_MAX_UPLOAD_MB` / `LAB_MAX_ROWS` | `24` / `100000` | Upload size and dataset row limits |
| `LAB_WORKERS` / `LAB_THREADS` | `1` / `1` | Background worker concurrency and numeric thread limits |
| `LAB_JOB_TIMEOUT_SECONDS` | `1800` | Background job timeout in seconds |
| `LAB_EDA_POINTS` / `LAB_EDA_HEAVY_ROWS` | `3500` / `8000` | Point-display and expensive analysis budgets |
| `LAB_MONITORING` | `0` | Enables optional runtime monitoring when set to `1` |

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `.\.venv\Scripts\python.exe` is unrecognized inside `backend` | Use `..\.venv\Scripts\python.exe`. If `(.venv)` is already active, `python -m app.worker` also works. |
| SQLite reports `no such table: records` | From `backend/`, run `..\.venv\Scripts\python.exe -m alembic upgrade head` on Windows or `../.venv/bin/python -m alembic upgrade head` on macOS/Linux. Check that both processes use the same storage and database settings, then restart the Worker. |
| `node` or `npm.cmd` is unrecognized | Add the exact directory containing `node.exe` and `npm.cmd` to PATH and verify with the version commands before proceeding. |
| pip reports `No matching distribution found` for Plotly | Confirm Python 3.12 and check the preceding pip network/index output. If your network allows PyPI, retry the full requirements install with the command below. |
| The app opens but jobs stay queued | Check that the Worker window is running and shares the API's database and storage. Check the API health URL. |

```powershell
# From the project root
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r .\backend\requirements.txt
```

## Project layout and verification

| Directory | Responsibility |
| --- | --- |
| `frontend/` | Next.js workspace, React components and Playwright browser tests |
| `backend/` | FastAPI, worker, EDA engine, model pipelines, Alembic migrations and Python tests |
| `examples/` and `scripts/` | Synthetic data, demo automation, performance measurements and screenshot capture |
| `docs/` | [EDA guide](docs/EDA_STUDIO.md), [visualization catalog](docs/VISUALIZATION_CATALOG.md), [performance benchmarks](docs/PERFORMANCE.md), [engineering notes](docs/engineering.md) and [legacy Streamlit guide](docs/LEGACY_STREAMLIT.md) |

To verify changes, install `pytest`, `ruff` and `httpx` in the backend environment, then run the following from `backend/`:

```bash
ruff check .
ruff format --check .
python -m pytest -q
```

From `frontend/`, run:

```bash
npm run lint
npm run format:check
npm run typecheck
npm run build
npx playwright install chromium
npm test
```

Run the browser tests with the API, Worker and frontend serving the local test workspace. Evaluation artifacts identify the source dataset and split. Supervised preprocessing fits within each training partition, and compatible comparisons preserve the evaluation boundaries. See the [measured performance results](docs/PERFORMANCE.md) for workloads and reproduction commands.

ML Lablator is intended for local or trusted self-hosted use. Public deployment requires authentication, authorization and isolation. See the [repository](https://github.com/HosseinHeydari2004/Data-Science-Laboratory) for project history and issues.

