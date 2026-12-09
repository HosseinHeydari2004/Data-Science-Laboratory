# ML Lablator v2 engineering notes

## Migration

The GitHub checkout was used as the base because it contains later Streamlit fixes than the supplied project archive. The web application is now a Next.js client backed by a versioned FastAPI API and a standalone Python worker. The original source remains in place for users who still need the old entry point. The new data and experiment store starts empty. Existing standalone Streamlit exports have no automatic import path into the registry.

The original separation between EDA, preprocessing, estimators and evaluation informed the new Python modules. The web UI now uses typed forms and the API's model parameter schemas. Persistence covers dataset versions, experiment configurations and outcomes, background jobs, optimization and explanation results, model metadata and configuration templates.

## Machine learning changes

- Dataset edits produce immutable, fingerprinted Parquet versions with stable sample identifiers.
- Learned transformations are fitted in an sklearn pipeline inside each training fold. Saved pipelines apply the same input schema and transformations during prediction.
- Classification aligns probability columns to the class mapping. Binary and multiclass runs produce class-specific ROC and precision–recall data, a confusion matrix and classification reports.
- Compatible groups match the dataset version, target, task, validation strategy and split fingerprint. Holdout results are excluded from the leaderboard.
- Ablation variants preserve folds, target and seed. Each variant records the single edited factor and emits paired and aggregate deltas for compatible runs.
- Optuna scores cross-validation folds. Any final test dataset should be kept separate from optimization and imported independently for prediction.
- SHAP uses bounded permutation explanations in transformed feature space. The permutation-importance chart labels its validation interpretation after a full-data refit.
- DBSCAN noise is excluded from cluster validity scores. Algorithms without out-of-sample prediction surface an error if used for inference.
- Notebook bundles include the exact dataset artifact and the source needed to reconstruct the run without an API server.

## Verification

Run the backend tests with `pytest -q` from `backend/`. The integration suite exercises version creation and navigation, workbook sheet selection, multiclass evaluation, grouped and temporal splits, leakage checks, serializable pipelines, prediction, equivalent and non-equivalent comparisons, cancellation and retry, SHAP, Optuna, clustering and notebook format validation.

Run `npm run lint`, `npm run format:check`, `npm run typecheck`, `npm run build` and `npm test` from `frontend/`. The browser test drives a real API and worker from upload through notebook download. The screenshot script additionally drives a seeded workspace through the feature gallery and checks browser exceptions and API errors.

| Check | Local result |
| --- | --- |
| Pytest | 11 passed |
| Playwright against the Next.js production build | 1 end-to-end workflow passed |
| Browser gallery | 17 screenshots captured without uncaught browser errors or failing API requests |
| Offline notebooks | Supervised, clustering and paired ablation notebooks reproduced saved metrics and split fingerprints |
| Python and frontend static checks | Ruff, ESLint, Prettier, TypeScript and the Next.js production build passed |
| Database smoke checks | SQLite upgrade and schema check passed. PostgreSQL 19 beta passed migration, dataset upload, job claim, training and persisted metrics. |

## Remaining scope

- The application has JSON and notebook exports. Scheduled or formatted PDF reports are outside the current report workspace.
- Prediction shows class probabilities when supported. Local SHAP selects an evaluated sample in Explainability. Arbitrary single-prediction SHAP is not wired into the Prediction Playground.
- Tables expose search and filtering relevant to each workflow. Experiment sorting by name or duration applies to the loaded page. Dataset versions support a linear parent navigation path and a lineage list. Redo chooses the newest child when a version has multiple children.
- EDA provides IQR flags, manual clipping and filtering. Isolation Forest stays available in the original Streamlit source. Learning curves remain in the legacy plotting code.
- A single worker supervisor starts isolated job processes with bounded concurrency, memory-aware admission and hard deadlines. See [performance engineering](PERFORMANCE.md) for measurements and tuning.
- Docker Compose YAML was validated. Container startup requires a Docker-enabled environment.
- Advanced widget coverage remains limited. For example, the data explorer uses manual date conversion, and the form renders the estimator parameters described by the API catalogue.
