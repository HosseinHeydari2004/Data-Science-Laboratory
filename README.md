<div align="center">

# 🧪 ML Lablator

### Your local machine learning laboratory

**Explore data. Engineer features. Train models. Explain predictions. Reproduce experiments.**

An integrated, local-first machine learning workspace for tabular data, built for analysts, data scientists, machine learning engineers, and students.

[![Version](https://img.shields.io/badge/version-2.0.0-7C3AED?style=for-the-badge)](desktop/package.json)
[![Platform](https://img.shields.io/badge/desktop-Windows%20x64-0078D4?style=for-the-badge&logo=windows&logoColor=white)](#windows-desktop)
[![EDA Studio](https://img.shields.io/badge/EDA-156%20charts-6D4AFF?style=for-the-badge&logo=plotly&logoColor=white)](docs/VISUALIZATION_CATALOG.md)
[![Deployment](https://img.shields.io/badge/local%20first-Docker%20optional-16A34A?style=for-the-badge)](#quick-start)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Node.js](https://img.shields.io/badge/Node.js-24-339933?style=flat-square&logo=node.js&logoColor=white)](https://nodejs.org/)
[![Next.js](https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=next.js&logoColor=white)](frontend/package.json)
[![React](https://img.shields.io/badge/React-19-149ECA?style=flat-square&logo=react&logoColor=white)](frontend/package.json)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Electron](https://img.shields.io/badge/Electron-Desktop-47848F?style=flat-square&logo=electron&logoColor=white)](desktop/package.json)
[![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)](#data-and-configuration)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)](#docker-compose)

[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](backend/requirements.txt)
[![XGBoost](https://img.shields.io/badge/XGBoost-EB6508?style=flat-square)](backend/requirements.txt)
[![LightGBM](https://img.shields.io/badge/LightGBM-22C55E?style=flat-square)](backend/requirements.txt)
[![Optuna](https://img.shields.io/badge/Optuna-Optimization-2C80C5?style=flat-square)](backend/requirements.txt)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-9333EA?style=flat-square)](backend/requirements.txt)
[![PyInstaller](https://img.shields.io/badge/PyInstaller-Packaging-FFB000?style=flat-square)](backend/desktop.spec)
[![NSIS](https://img.shields.io/badge/NSIS-Windows%20Installer-0078D4?style=flat-square)](desktop/package.json)

[Features](#features) · [Gallery](#application-gallery) · [Windows Desktop](#windows-desktop) · [Quick Start](#quick-start) · [Architecture](#architecture) · [Documentation](#documentation)

</div>

---

<div align="center">
  <img src="docs/ML-Lablator-Demo.gif" alt="ML Lablator application demonstration" width="100%">
  <sub>Explore the complete machine learning workflow inside a unified workspace.</sub>
</div>

## Overview

ML Lablator brings data exploration, preprocessing, model training, experiment tracking, explainability, and reporting into one application. Instead of repeatedly assembling separate notebooks and scripts, work with versioned datasets, consistent evaluation splits, and reusable machine learning artifacts.

Choose the workflow that fits your environment:

| Edition | Recommended for |
| :--- | :--- |
| **Windows Desktop** | A standalone desktop workspace with bundled runtimes and automated local services. Windows packaging and verification pipeline included. |
| **Native Web Workspace** | Local development on Windows, macOS, or Linux, without Docker. |
| **Docker Compose** | Reproducible, containerized development and trusted self-hosting. |

> [!IMPORTANT]
> The Windows desktop source, build script, and CI workflow are included. Linux production and integration tests passed; the Windows installer still needs to be built and verified on a Windows host. See the [verification record](docs/WINDOWS_VERIFICATION.md) for the precisely tested scope.

## Features

| Module | Capabilities |
| :--- | :--- |
| **Dataset Explorer** | Import CSV, TSV, Excel, and Parquet; inspect rows and maintain immutable dataset versions. |
| **EDA Studio** | Explore 156 charts, statistical tests, missing values, outliers, relationships, time series, cloud rates, and OHLC data. |
| **Dashboard Builder** | Configure charts, apply shared filters, inspect underlying rows, and save reusable layouts. |
| **Data Preparation** | Create reproducible preprocessing recipes and cleaned dataset versions. |
| **Model Training** | Train classification and regression pipelines using holdout, cross-validation, grouped, or temporal splits. |
| **Experiment Tracking** | Compare compatible experiments, performance metrics, prediction errors, and evaluation artifacts. |
| **Hyperparameter Optimization** | Optimize supported model configurations with Optuna. |
| **Clustering & Dimensionality Reduction** | Explore unsupervised patterns and lower-dimensional representations. |
| **Ablation Lab** | Compare controlled, single-factor variants against a baseline using the same evaluation split. |
| **Explainable AI** | Inspect supported SHAP explanations and understand model behavior. |
| **Model Registry & Prediction** | Register trained models and perform single or batch predictions. |
| **Reports & Exports** | Export supported PNG, SVG, CSV, HTML, PDF, Jupyter Notebook, and dashboard JSON outputs. |

### Reproducibility by design

- Dataset versions identify the input used for analysis and training.
- Supervised preprocessing is fitted within each training partition.
- Evaluation artifacts identify the source dataset and split.
- Compatible experiment comparisons retain evaluation boundaries.
- Exported EDA reports pin the underlying dataset version.

## Application Gallery

| Workspace Overview | EDA Studio |
| :---: | :---: |
| <img src="docs/screenshots/overview-dark.png" alt="Dark mode workspace overview" width="100%"> | <img src="docs/screenshots/eda-overview.png" alt="EDA Studio overview" width="100%"> |
| **Model Training** | **Experiment Comparison** |
| <img src="docs/screenshots/training-workspace.png" alt="Model training workspace" width="100%"> | <img src="docs/screenshots/experiment-comparison.png" alt="Experiment comparison" width="100%"> |
| **SHAP Explainability** | **Saved Dashboards** |
| <img src="docs/screenshots/shap-explainability.png" alt="SHAP explainability" width="100%"> | <img src="docs/screenshots/eda-dashboard-light.png" alt="Saved EDA dashboard in light mode" width="100%"> |

<div align="center">

[View the complete screenshot gallery →](docs/screenshots/README.md)

</div>

## Quick Start

| Method | Requirements |
| :--- | :--- |
| [Windows Desktop](#windows-desktop) | Windows x64; Python 3.12 x64 and Node.js 24 x64 **for building** |
| [Windows native](#windows-powershell-without-docker) | Python 3.12, Node.js 24, npm |
| [macOS / Linux native](#macos-and-linux-without-docker) | Python 3.12, Node.js 24, npm |
| [Docker Compose](#docker-compose) | Docker and Compose plugin |

Obtain the repository or extract the source archive, and open the project root (the folder containing `backend/` and `frontend/`).

```bash
git clone https://github.com/HosseinHeydari2004/Data-Science-Laboratory.git
cd Data-Science-Laboratory
```

## Windows Desktop

ML Lablator uses Electron to open the existing Next.js interface in a desktop window and supervises the local FastAPI backend and background Worker.

### Build the Windows installer

**Developer requirements:** Windows x64, Python 3.12 x64 available as `python.exe`, and Node.js 24 x64 with npm.

From the project root, check the runtimes:

```powershell
python --version
node --version
node -p "process.arch"
npm.cmd --version
```

For a portable Node.js distribution, add the folder containing `node.exe` and `npm.cmd` to your current PowerShell session. Replace the example with your own path:

```powershell
$env:Path = "B:\node-v24.24.0-win-x64;$env:Path"
```

Build and run the automated checks:

```powershell
.\scripts\build-windows.ps1
```

If PowerShell blocks the trusted local build script because it is unsigned, use a temporary process-scoped policy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\scripts\build-windows.ps1
```

The build produces the following file if it succeeds:

```text
desktop/dist/ML-Lablator-Setup-x64.exe
```

The pipeline installs dependencies, packages Python services, builds the standalone Next.js frontend, runs verification checks, and generates the NSIS installer. If a native dependency cannot be frozen with PyInstaller, use the alternative bundled-runtime mode:

```powershell
.\scripts\build-windows.ps1 -BackendMode Runtime
```

### Install and use

1. Obtain the installer from a successful local build or [GitHub Releases](https://github.com/HosseinHeydari2004/Data-Science-Laboratory/releases) after a verified release is published.
2. Run `ML-Lablator-Setup-x64.exe` and follow the installation wizard.
3. Launch **ML Lablator** from the Start Menu or desktop shortcut.
4. Wait for the local workspace to initialize.

The packaged application is designed to bundle its required runtimes, so Python, Node.js, and Docker are not required on the end-user PC. The installer is unsigned unless signing is configured, so Windows SmartScreen may display a warning.

### Build and release with GitHub Actions

[![Windows desktop workflow](https://github.com/HosseinHeydari2004/Data-Science-Laboratory/actions/workflows/windows-desktop.yml/badge.svg)](https://github.com/HosseinHeydari2004/Data-Science-Laboratory/actions/workflows/windows-desktop.yml)

The workflow builds and verifies the installer on a Windows runner. Trigger it manually in the Actions tab, or push a version tag matching `desktop/package.json` after updating the version and lockfile. Release publishing depends on the successful build and verification job.

For process supervision, security, acceptance checks, and release engineering, see [Windows Desktop Engineering](docs/WINDOWS_DESKTOP.md).

## Native Development

Run the API, Worker and frontend in three separate terminals, starting from the project root. Wait for the API startup to finish before launching the Worker. Keep all three processes running while using the web workspace.

### Windows PowerShell without Docker

**Terminal 1 — backend and database migration**

```powershell
py -3.12 --version
if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    py -3.12 -m venv .venv
}
.\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
Set-Location .\backend
..\.venv\Scripts\python.exe -m alembic upgrade head
..\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

**Terminal 2 — Worker**

```powershell
Set-Location .\backend
..\.venv\Scripts\python.exe -m app.worker
```

**Terminal 3 — frontend**

```powershell
node --version
npm.cmd --version
Set-Location .\frontend
npm.cmd ci
npm.cmd run dev
```

### macOS and Linux without Docker

**Terminal 1 — backend and database migration**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
cd backend
../.venv/bin/python -m alembic upgrade head
../.venv/bin/python -m uvicorn app.main:app --port 8000
```

**Terminal 2 — Worker**

```bash
cd backend
../.venv/bin/python -m app.worker
```

**Terminal 3 — frontend**

```bash
cd frontend
npm ci
npm run dev
```

After the first setup, dependency installation can be skipped until requirements or lockfiles change. Apply Alembic migrations again after updating the project and before starting the services.

### Docker Compose

With Docker and the Compose plugin installed:

```bash
docker compose up --build
```

Compose migrates the database before starting the Worker. Stop the services while retaining the workspace volume:

```bash
docker compose down
```

### Demo and API

For native and Docker web workflows, use the following default addresses:

| Service | Address |
| :--- | :--- |
| Web Workspace | [http://localhost:3000](http://localhost:3000) |
| FastAPI / Swagger UI | [http://localhost:8000/docs](http://localhost:8000/docs) |
| API Health Check | [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health) |

The desktop edition manages its own localhost ports, selecting alternatives if necessary.

Generate deterministic demo datasets from the project root:

```powershell
.\.venv\Scripts\python.exe .\examples\generate.py .\samples
```

On macOS/Linux:

```bash
.venv/bin/python examples/generate.py ./samples
```

### Your first experiment

1. Import a dataset from **Datasets**.
2. Open **EDA Studio**, inspect the data and save a dashboard.
3. Create a cleaned version in **Prepare**.
4. Configure a model and validation strategy in **Train**.
5. Compare model runs in **Experiments** and inspect supported explanations.
6. Register a chosen model and make predictions, or export the analysis.

## Architecture

```mermaid
flowchart TD
    DESKTOP["Electron Desktop"]
    WEB["Next.js / React Workspace"]
    API["FastAPI Backend"]
    DB[("SQLite / PostgreSQL for web deployments")]
    WORKER["Background Worker"]
    ML["EDA Engine and ML Pipelines"]
    FILES[("Dataset versions and model artifacts")]
    DESKTOP --> WEB
    WEB -->|HTTP API| API
    API -->|Persist jobs and metadata| DB
    DB <-->|Claim jobs and record results| WORKER
    WORKER --> ML
    API <--> FILES
    ML <--> FILES
```

The desktop supervisor initializes writable storage, migrates the database, starts the API, checks readiness, launches the Worker and production frontend, and then opens the Electron window. The desktop edition uses local SQLite by default; PostgreSQL is an optional configuration for web deployments.

### Core stack

| Layer | Technologies |
| :--- | :--- |
| Frontend | Next.js, React, TypeScript, Tailwind CSS, Plotly.js |
| Backend | FastAPI, Uvicorn, Pydantic, SQLAlchemy, Alembic |
| Machine Learning | scikit-learn, XGBoost, LightGBM, Optuna, SHAP, UMAP |
| Data Processing | pandas, NumPy, SciPy, PyArrow |
| Storage | SQLite; optional PostgreSQL for web deployments |
| Desktop | Electron, Node.js, PyInstaller, Electron Builder, NSIS |
| Verification | Pytest, Ruff, Playwright, Node test runner, GitHub Actions |

## Data and Configuration

### Persistent desktop storage

The desktop workspace stores data outside the installation directory:

```text
%LOCALAPPDATA%\ML Lablator\
├── storage/          # lab.db, datasets, trained models, experiments, dashboards
├── electron/         # Chromium profile and session data
├── preferences.json  # Appearance preferences
├── logs/             # Service diagnostics
└── cache/            # Rebuildable native/JIT caches
```

For the native web edition, the default database is `backend/storage/lab.db`. Start the API and Worker from `backend/` so they share the same database and artifacts.

> [!TIP]
> Close the application and back up the entire storage directory before migrating or upgrading. Do not copy only the SQLite database while the workspace is active or merge databases manually.

### Environment variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LAB_STORAGE` | `storage` | Data and artifact directory, relative to the backend working directory unless absolute. |
| `LAB_DATABASE_URL` | SQLite under `LAB_STORAGE` | Optional alternative database connection, including PostgreSQL for web deployments. |
| `LAB_API_URL` | `http://127.0.0.1:8000` | Backend target for the native frontend. |
| `LAB_MAX_UPLOAD_MB` | `24` | Maximum upload size in MB. |
| `LAB_MAX_ROWS` | `100000` | Dataset row limit. |
| `LAB_WORKERS` / `LAB_THREADS` | `1` / `1` | Worker concurrency and numeric thread limits. |
| `LAB_JOB_TIMEOUT_SECONDS` | `1800` | Background job timeout. |
| `LAB_EDA_POINTS` / `LAB_EDA_HEAVY_ROWS` | `3500` / `8000` | Chart point and expensive analysis budgets. |
| `LAB_MONITORING` | `0` | Set to `1` to enable runtime monitoring. |

See [example configuration](.env.example). When setting custom storage or a database connection, keep the same values for migrations, the API, and the Worker.

## Testing and Verification

[![Backend tests](https://img.shields.io/badge/backend-18%20passed-16A34A?style=flat-square)](docs/WINDOWS_VERIFICATION.md)
[![Browser tests](https://img.shields.io/badge/browser-2%20passed-16A34A?style=flat-square)](docs/WINDOWS_VERIFICATION.md)
[![Supervisor tests](https://img.shields.io/badge/supervisor-3%20passed-16A34A?style=flat-square)](docs/WINDOWS_VERIFICATION.md)
[![Windows verification](https://img.shields.io/badge/Windows%20installer-verification%20pending-D97706?style=flat-square)](docs/WINDOWS_VERIFICATION.md)

These static badges reflect the recorded Linux verification run, **not** a claim that the current commit or Windows installer has passed CI.

**Backend**, with `pytest`, `ruff`, and `httpx` installed in the backend environment:

```bash
ruff check .
ruff format --check .
python -m pytest -q
```

**Frontend**, from `frontend/`:

```bash
npm run lint
npm run format:check
npm run typecheck
npm run build
npx playwright install chromium
npm test
```

**Desktop supervisor**, from `desktop/` with dependencies installed:

```bash
npm test
```

Run browser tests with the API, Worker, and frontend serving a local test workspace. The Windows build script runs its own verification pipeline. Do not publish an installer built with `-SkipTests` without independent verification.

See [verification results](docs/WINDOWS_VERIFICATION.md), [verification logs](docs/verification-logs/), and [performance benchmarks](docs/PERFORMANCE.md).

## Project Structure

```text
Data-Science-Laboratory/
├── backend/                 # API, Worker, ML, EDA and migrations
│   ├── app/
│   ├── migrations/
│   ├── tests/
│   ├── desktop_entry.py
│   └── desktop.spec
├── frontend/                # Next.js workspace and browser tests
│   ├── src/
│   └── tests/
├── desktop/                 # Electron, lifecycle supervisor and packaging
├── examples/                # Deterministic demo datasets
├── scripts/                 # Build, benchmark and demo utilities
│   └── build-windows.ps1
├── docs/                    # Guides, screenshots and verification
├── .github/workflows/       # Windows CI and release workflow
└── docker-compose.yml       # Containerized deployment
```

The legacy Streamlit implementation remains in `Core/`, `components/`, `Untils/`, and associated files; see the [legacy guide](docs/LEGACY_STREAMLIT.md).

## Troubleshooting

| Issue | Resolution |
| :--- | :--- |
| PowerShell blocks the Windows build script | Use the process-scoped policy shown in [Windows Desktop](#windows-desktop) only for the trusted script. |
| Node.js 24 x64 is required | Set PATH to the Node.js 24 x64 directory and verify `node --version` and `node -p "process.arch"`. |
| Node or npm is not recognized | Add the directory containing `node.exe` and `npm.cmd` to PATH. |
| Python 3.12 x64 is required | Confirm that `python.exe` resolves to the 64-bit Python 3.12 installation. |
| SQLite: no such table: records | Run Alembic migrations from `backend/` and confirm matching database settings. |
| Jobs remain queued | Confirm the Worker is running and shares the API storage and database. |
| A dependency cannot be frozen | Try the documented `-BackendMode Runtime` packaging alternative and verify the resulting application. |
| Desktop startup fails | Inspect `%LOCALAPPDATA%\ML Lablator\logs` and confirm sufficient disk space. |
| pip cannot find Plotly | Confirm Python 3.12 and check the package index and connectivity. |

If your network permits access to the public PyPI index, native Windows dependency installation can be retried from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r .\backend\requirements.txt
```

## Documentation

| Guide | Description |
| :--- | :--- |
| [EDA Studio](docs/EDA_STUDIO.md) | Data analysis workflow, exports and limitations. |
| [Visualization Catalog](docs/VISUALIZATION_CATALOG.md) | Full chart catalog and configuration. |
| [Application Gallery](docs/screenshots/README.md) | Workspace screenshots. |
| [Windows Desktop](docs/WINDOWS_DESKTOP.md) | Architecture, build and acceptance instructions. |
| [Verification Record](docs/WINDOWS_VERIFICATION.md) | Executed tests and outstanding Windows release checks. |
| [Performance](docs/PERFORMANCE.md) | Measured benchmarks and reproduction instructions. |
| [Engineering Notes](docs/engineering.md) | Development and architectural decisions. |
| [Legacy Streamlit](docs/LEGACY_STREAMLIT.md) | Earlier implementation. |

## Security & Deployment

ML Lablator is intended for local or trusted self-hosted use. The desktop edition is designed around local services, restricted navigation, and an isolated renderer. Public web deployment requires additional authentication, authorization, network controls, and tenant isolation. Verify the installer and deployment environment before distribution.

---

<div align="center">

**ML Lablator — from raw data to reproducible machine learning experiments.**

[![Repository](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/HosseinHeydari2004/Data-Science-Laboratory)
[![Issues](https://img.shields.io/badge/Feedback-Issues-7C3AED?style=for-the-badge&logo=github&logoColor=white)](https://github.com/HosseinHeydari2004/Data-Science-Laboratory/issues)

</div>
