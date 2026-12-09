# ML Lablator

**Build. Experiment. Compare. Understand.**

ML Lablator is a local machine learning workspace for tabular data. Import a dataset, prepare immutable versions, train estimators and trace each score back to the configuration and samples that produced it.

![ML Lablator overview](docs/screenshots/overview-dark.png)

## From a dataset to an experiment

1. **Explore** CSV, TSV, Excel or Parquet datasets. Inspect server-paginated records, missing values, distributions and correlations.
2. **Prepare** deterministic edits, preview their effect and commit a dataset version. Restore earlier versions through the lineage panel.
3. **Train** a supervised model with fold-local preprocessing or explore structure with clustering and dimensionality reduction.
4. **Compare** compatible evaluation groups. The leaderboard uses cross-validation scores. The error-analysis workspace traces predictions back to stable sample IDs.
5. **Explain and deliver** with SHAP, Optuna studies, a model registry, single or batch inference and reproducible notebook bundles.

| Capability | Supported |
| --- | --- |
| Classification | Logistic regression, random forest, decision tree, KNN, SVM, Gaussian naive Bayes, AdaBoost, Extra Tree, Extra Trees, gradient boosting, XGBoost, LightGBM and MLP |
| Regression | Linear, Ridge, Lasso, ElasticNet, random forest, decision tree, KNN, SVR, gradient boosting, AdaBoost, Extra Tree, Extra Trees, XGBoost, LightGBM and MLP |
| Unsupervised | K-Means, DBSCAN, agglomerative clustering and Gaussian mixtures. PCA, t-SNE and UMAP for visualization |
| Validation | Holdout, stratified holdout, K-Fold, stratified K-Fold, grouped and temporal splits |
| Processing | Simple and KNN imputation, scaling, one-hot and ordinal encoding, fold-local target encoding, variance filtering and polynomial features |

## Ablation Lab

Choose a completed supervised experiment and change one factor such as scaling, imputation, encoding, a feature or an eligible estimator parameter. Each variant keeps the baseline's dataset version, target, validation settings and seed. The comparison checks the split fingerprint before showing paired deltas.

![Ablation Lab](docs/screenshots/ablation-lab.png)

See the [application gallery](docs/screenshots/README.md) for recording, evaluation, explanation and prediction screens.

## Architecture

```mermaid
flowchart TB
    Browser["Next.js workspace"] --> API["FastAPI REST and events"]
    API --> DB["SQLite or PostgreSQL"]
    Worker["Python worker"] --> DB
    API --> Files["Parquet and Joblib storage"]
    Worker --> Files
    Worker --> ML["Scikit-learn, SHAP and Optuna"]
```

| Path | Responsibility |
| --- | --- |
| `frontend/src/components/` | Typed workspace, TanStack queries and tables, Plotly charts and experiment forms |
| `backend/app/` | Versioned API, deterministic preparation, estimator pipelines, persisted jobs and exports |
| `backend/migrations/` | Alembic schema |
| `backend/tests/`, `frontend/tests/` | Backend and browser workflow tests |
| `examples/`, `scripts/` | Deterministic datasets, demo seeding and screenshot automation |

## Run locally

### Docker Compose

Install Docker with the Compose plugin, then run:

```sh
docker compose up --build
```

Open [the workspace](http://localhost:3000) or [the interactive API reference](http://localhost:8000/docs). The backend migrates the database before the worker starts. The named volume stores the database and artifacts.

### Python and Node.js

Use Python 3.12 and Node.js 24.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cd backend
python -m alembic upgrade head
python -m uvicorn app.main:app --port 8000
```

Run the worker in a second terminal and the frontend in a third terminal:

```sh
cd backend
../.venv/bin/python -m app.worker
```

```sh
cd frontend
npm ci
npm run dev
```

Both Python processes must use the same database and artifact directory. Start them from `backend/` with default settings, or set identical environment variables for both.

| Variable | Default |
| --- | --- |
| `LAB_STORAGE` | `storage` relative to the backend working directory |
| `LAB_DATABASE_URL` | SQLite database under `LAB_STORAGE`. Use a `postgresql+psycopg://` URL for PostgreSQL |
| `LAB_MAX_UPLOAD_MB` | 24 |
| `LAB_MAX_ROWS` | 100000 |
| `LAB_WORKERS` | 1 within a single worker process |
| `LAB_ORIGINS` | Loopback origins on port 3000 |
| `LAB_API_URL` | `http://127.0.0.1:8000` for local Next.js rewrites. Set before building |

## Demo and API

Run the services against a fresh database. Generate example inputs with `python examples/generate.py /tmp/lablator-samples`, or seed and execute the full demo against the running stack:

```sh
pip install httpx playwright
python -m playwright install chromium
python scripts/seed_demo.py > /tmp/lablator-demo.json
python scripts/capture_screenshots.py /tmp/lablator-demo.json
```

The versioned API lives under `/api/v1`. Job state streams through `GET /api/v1/jobs/{id}/events`. Algorithms and parameter schemas are discoverable through `/algorithms` and `/parameters`. Use the OpenAPI interface to explore requests and responses.

## Reproducibility

A trained artifact carries preprocessing and the estimator in one pipeline. For supervised evaluation, transformations fit within each training partition, including preprocessing during ablation and optimization. Held-out scoring uses a pipeline fitted on development rows. Cross-validation scores use out-of-fold predictions, after which the final pipeline refits on all eligible samples. Optuna consumes cross-validation metrics and leaves any separately reserved external test data outside the study. Grouped and temporal splits preserve their boundaries. Target encoding is disabled for grouped and temporal validation because its internal cross-fitting does not preserve those boundaries.

The experiment export preserves the configuration, dependency versions, dataset hash and split hash. The notebook bundle includes the exact Parquet version and validates the notebook format on generation. Identical configurations can yield slightly different results across software versions or hardware.

## Development and contribution

```sh
pip install pytest ruff httpx
(cd backend && ruff check . && ruff format --check . && pytest -q && alembic check)
(cd frontend && npm run lint && npm run format:check && npm run typecheck && npm run build)
(cd frontend && npm test)
```

Run the browser test with the API, worker and frontend serving a writable local workspace. Include reproducible dataset and split details in pull requests that change evaluation behavior. The previous Streamlit source remains available in the repository as a reference and legacy entry point. This repository does not currently declare a license.

## Performance

The performance pass reduces work across dataset reads, experiment history and the browser. See [measured before-and-after results and resource settings](docs/PERFORMANCE.md) for reproduction commands and full results.

On the 1M-row synthetic CSV, upload measured **11,059.7 → 2,104.4 ms** and peak process RSS moved from **1,799 to 1,182 MiB**. Production Overview transferred **1,601.4 → 553.3 KiB** of JavaScript. The test exercised dataset exploration. Training retains its separate row ceiling.

## Scope and limitations

ML Lablator is designed for local or trusted self-hosted use. Public or multi-user deployment requires authentication, authorization, isolation and operational hardening. The worker supervisor stops isolated job processes on cancellation or when their configured deadline expires. The worker recovers interrupted jobs as failed, and users can retry them as new jobs. PostgreSQL runs through SQLAlchemy and Alembic. See the [engineering notes](docs/engineering.md) for the implementation and verification status.
