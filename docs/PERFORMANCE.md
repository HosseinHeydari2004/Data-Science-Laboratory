# ML Lablator performance

## Method

The baseline is `46aec1f`, the full-stack implementation before this performance pass. Both versions ran on the same Linux x86-64 executor with an AMD EPYC 9V74, nine CPUs visible to the process and 9,967 MiB of host memory reported by psutil. Python was 3.12.16, Node.js was 24.22.3 and Chromium was 158.0.8127.0. Service benchmarks used SQLite and one BLAS/OpenMP thread. GPU execution was disabled.

The service benchmark generates eight numeric columns, one categorical column and one binary label from a fixed NumPy seed. Each run creates a fresh database and uses the real FastAPI routes through TestClient. Times include service work, response serialization and local HTTP client overhead. CSV parsing, the first upload and cold queries use one observation each. Warm paths use seven observations and training uses the median of three four-fold logistic-regression runs. Peak RSS is for the full benchmark process, including its synthetic input and the inline worker used by TestClient. Dataset benchmarks run at 1K, 10K, 100K and 1M rows. Model work stops at 10K rows in this benchmark.

Browser results use five fresh desktop Chromium contexts against production Next.js and a live API. The Overview has one imported dataset so it renders the actual activity chart. “Ready” includes the API indicator, chart paint and Playwright's network-idle interval. JavaScript uses transferred encoded body bytes. Lighthouse 13.7.0 ran one desktop audit per checkout with provided throttling. Its score and timings are individual observations. The React profiling build uses a separate run and is excluded from production bundle comparisons.


## Measured results

All service times below are milliseconds. Peak RSS uses MiB. The left value is the baseline and the right value is the optimized build.

| Rows | Upload | First preview | Warm preview | Warm full EDA | Peak RSS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 40.2 → 33.5 | 20.9 → 6.3 | 7.0 → 2.7 | 22.9 → 6.5 | 230 → 232 |
| 10,000 | 91.4 → 63.1 | 17.4 → 8.4 | 9.6 → 3.6 | 33.0 → 6.8 | 275 → 265 |
| 100,000 | 1,092.0 → 217.5 | 55.0 → 8.8 | 22.9 → 3.0 | 105.4 → 5.8 | 373 → 329 |
| 1,000,000 | 11,059.7 → 2,104.4 | 212.8 → 9.0 | 140.6 → 3.4 | 1,231.1 → 6.3 | 1,799 → 1,182 |

| Workload at 10K rows | Baseline → optimized, ms |
| --- | ---: |
| CSV parser | 62.2 → 9.5 |
| Training with four folds | 674.2 → 611.8 |
| Single prediction | 29.5 → 19.2 |
| Batch of 1,000 predictions | 40.8 → 21.7 |
| Experiment comparison | 119.9 → 106.5 |
| Paginating a 104-run history with large evaluation records | 140.4 → 7.3 |

The 1K and 10K workloads produced identical split fingerprints and accuracies in both builds. For the unfiltered history query, SQLite's plan switched from the status index plus a temporary B-tree for ordering to the new `(kind, created)` index. The uncached 1M-row full EDA took 1,245.8 → 996.2 ms. Startup, cold queries and small-workload RSS varied between runs. Detailed readings include slower observations. In-process startup at 10K was 1,556 → 1,698 ms. Effective batch inference throughput was 24,522 → 45,979 rows/s. Million-row upload throughput was 6.7 → 35.2 MB/s.

| Browser measurement | Baseline → optimized |
| --- | ---: |
| Encoded JavaScript, KiB | 1,601.4 → 553.3 |
| Overview ready, ms | 999.1 → 739.6 |
| Main-thread script duration, ms | 87.1 → 55.1 |
| First contentful paint, ms | 76.0 → 100.0 |
| Lighthouse performance score | 76 → 94 |
| Lighthouse total blocking time, ms | 611 → 196 |

The React profiling build recorded a median of 5 Overview commits and 13.8 ms of React render work across five cold navigations. The large transferred JavaScript and blocking time pointed to chart and route initialization as higher-impact targets than broader memoization.

| Active worker job | Job seconds | Health requests during job | Median health ms | Max health ms |
| --- | ---: | ---: | ---: | ---: |
| training | 14.66 | 162 | 1.45 | 67.44 |
| optuna | 6.35 | 73 | 1.46 | 5.21 |
| shap | 2.88 | 30 | 1.16 | 5.96 |

The API remained reachable while a real worker process trained, tuned and explained a random-forest model on 18K rows. A separate one-second worker limit stopped a process and recorded the timeout. A lightweight CI budget run passed locally, as did SQLite and PostgreSQL migration checks, PostgreSQL pagination and reads of external evaluation artifacts.

## Changes tied to the profiles

| Cost center | Change |
| --- | --- |
| Browser JavaScript and chart initialization | Route-based lazy imports preserve existing hash URLs. The basic Plotly bundle handles bar and scatter charts, the Cartesian bundle handles histograms, heatmaps and box plots, and specialized charts load the full bundle on demand. Charts initialize near the viewport. Reduced-motion mode skips the route animation. |
| Large tables and filtering | Server pagination limits data sent to the browser. Results with 60 or more rows mount a virtual row window. Search and preview filters debounce for 250 ms, and TanStack Query cancels superseded requests, deduplicates reads and keeps immutable version data fresh locally for five minutes. |
| CSV and Parquet | Multipart data is spooled and the parser consumes the spooled file. Common delimiters use the C parser. The upload is byte-capped, with a compatibility fallback for non-UTF-8 files. New Parquet writes use 8,192-row groups. Simple previews decode intersecting row groups. Column EDA and training use projection. Case-sensitive exact string matches can use Parquet predicates. CSV downloads stream in batches. |
| History and artifacts | SQL applies task, version, status and pagination before results reach Python. SQLite uses WAL and indexes for history and the queue. New evaluation rows, sample IDs and embeddings live in compressed files outside the database. Existing runs remain readable. Byte-identical Parquet artifacts share storage through hard links where supported. |
| Model work | Training hashes features once, assigns fold memberships in bulk and supports sparse one-hot representations for selected estimators. Optuna reuses raw input validation and schema conversion across trials while fitting each fold separately. Batch inference skips probability materialization when the endpoint only returns predictions. Repeated inference can reuse up to three recently loaded small model artifacts. |
| Responsiveness | A single supervisor dispatches jobs into isolated processes. Available CPUs and configured thread limits bound parallelism, and a memory gate pauses new jobs under load. Cancellation and deadlines can stop native code in the child process. The API applies gzip to larger responses and keeps training, Optuna and SHAP in the worker. |
| Cache identity | Preview and EDA keys include immutable version IDs, artifact fingerprints and query shape. Parameter keys use task and algorithm in a cache cleared on process restart. SHAP keys include the run request, fitted artifact identity, split and dataset fingerprints, model configuration and dependency versions. None of these caches shares a fitted transformation across folds. |

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `LAB_WORKERS` | `1` | Maximum jobs in one supervisor, capped by detected CPU availability. A detected GPU with GPU mode selected uses one concurrent worker. |
| `LAB_THREADS` | `1` | Per-job native and estimator thread budget, capped to avoid nested CPU oversubscription. |
| `LAB_JOB_TIMEOUT_SECONDS` | `1800` | Hard execution deadline measured from child-process launch. |
| `LAB_MIN_FREE_MB` | `256` | Admission threshold. It delays starting another job when reported available memory is low. |
| `LAB_DEVICE` | `cpu` | `auto` or `gpu` allows XGBoost and CUDA-enabled LightGBM to request an NVIDIA device. CPU fallback handles an unavailable GPU/runtime. |
| `LAB_CACHE_MB` | `24` | Per-API-process upper budget for encoded cache entries. Set `0` to disable retained entries. |
| `LAB_SHAP_CACHE_MB` | `24` | On-disk explanation result budget. Set `0` to disable reuse. |
| `LAB_MONITORING` | `0` | Set `1` on the API process to enable System monitoring in Settings. |
| `LAB_PREVIEW_MAX_ROWS` | `100` | Maximum rows per preview request. |
| `LAB_MAX_ROWS`, `LAB_MAX_UPLOAD_MB` | `100000`, `24` | Import ceilings. Model training keeps the separate 30,000-eligible-row ceiling. |

System monitoring samples resource usage every ten seconds and records rolling local API and inference latencies. CPU and total RAM figures describe the environment visible to the API process. Available memory also accounts for a readable cgroup v2 memory limit. GPU usage requires a working `nvidia-smi` command. Use the same storage and database settings for the API and worker.

## Reproduce

From the repository root, install the backend dependencies, `httpx` and `playwright`. Use a separate checkout of the baseline and run both commands from the same environment.

```bash
git worktree add --detach ../lablator-baseline 46aec1f
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/benchmark_performance.py --checkout ../lablator-baseline --rows 10000
python scripts/benchmark_performance.py --rows 10000
python scripts/benchmark_performance.py --rows 1000000
```

With a built frontend, running API and a workspace containing at least one uploaded dataset, run `python scripts/benchmark_browser.py`. For React-only timing, build the frontend with `NEXT_PUBLIC_LAB_PROFILE=1 npm run build -- --profile` before starting Next.js. The browser benchmark reports React work separately. Use the ordinary build for transfer-size comparisons. A corresponding Lighthouse run uses `lighthouse http://127.0.0.1:3000 --only-categories=performance --preset=desktop --throttling-method=provided`.

With the API and real worker running, `python scripts/benchmark_worker.py` measures health latency during training, tuning and explanation. To exercise time limits, start a separate worker against a clean workspace with `LAB_JOB_TIMEOUT_SECONDS=1`, then run `python scripts/benchmark_worker.py --expect-timeout`.

CI runs the small service benchmark and browser budgets with configurable thresholds. Million-row cases are manual. The measured reference inputs and results are in [performance-reference.json](../benchmarks/performance-reference.json).

## Capacity and limits

Keep the default 100K upload limit for regular interactive use. The 1M-row benchmark raised both upload limits for a 74.1 MB synthetic CSV. It establishes a useful exploration case and leaves the training ceiling at 30K rows. Plan for more than 2 GiB of free memory before such an upload, plus room for concurrent services and wider datasets. Full first-time EDA, arbitrary substring filtering and global sorting still scan data. Large plots are sampled or loaded only when needed. The frontend keeps the full Plotly bundle available for specialty charts.

The supervisor uses one process per active job. This adds interpreter startup overhead, especially on short runs, and isolated processes may duplicate model-library memory. The API and worker share a database and artifact volume. A distributed deployment would need shared artifact storage, worker leases and a memory-aware external scheduler. Legacy evaluation arrays stay in their original records until the run is rerun. GPU code paths remain hardware-dependent and were untested in the CPU benchmark environment.
