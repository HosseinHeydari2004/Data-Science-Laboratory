"use client";
import { useState } from "react";
import { Download, FlaskConical, GitCompareArrows, Play, Search } from "lucide-react";
import {
  API,
  Badge,
  Button,
  Card,
  DataTable,
  display,
  Empty,
  ErrorBox,
  Field,
  Heading,
  JobPanel,
  LinkButton,
  Metrics,
  Pager,
  Pending,
  pretty,
  request,
  useDebounced,
  Select,
  shortDate,
  useApi,
} from "./common";
import { Chart, colors } from "./chart";
import { ParameterControl, tasks } from "./train";
import type { Catalog, Comparison, Page, Parameter, Row, Run } from "./types";
import { RunTable } from "./run-table";
import type { Context } from "./workspace";

const minimize = ["rmse", "mse", "mae", "log_loss", "median_ae", "mape"];
export function Experiments({ context, tab }: { context: Context; tab: string }) {
  const [query, setQuery] = useState("");
  const [task, setTask] = useState("");
  const [status, setStatus] = useState("");
  const [page, setPage] = useState(0);
  const [sort, setSort] = useState("latest");
  const [version, setVersion] = useState("");
  const [picked, setPicked] = useState<string[]>([]);
  const search = useDebounced(query);
  const params = new URLSearchParams({
    q: search,
    task,
    status,
    page: String(page),
    size: "15",
    version,
  });
  const runs = useApi<Page<Run>>(`/experiments?${params}`, 2500);
  const complete = useApi<Page<Run>>("/experiments?status=completed&size=100", 2500);
  const visible = (runs.data?.items ?? [])
    .slice()
    .sort((a, b) =>
      sort === "name"
        ? a.name.localeCompare(b.name)
        : sort === "time"
          ? (a.duration ?? Infinity) - (b.duration ?? Infinity)
          : b.created.localeCompare(a.created),
    );
  function pick(id: string) {
    setPicked((current) =>
      current.includes(id) ? current.filter((value) => value !== id) : [...current, id].slice(-6),
    );
  }
  return (
    <div className="stack">
      <Heading
        title="Experiments"
        subtitle="Inspect all runs, rank compatible evaluations and compare training decisions."
        actions={
          <Button variant="primary" onClick={() => context.go("train")}>
            <Play size={15} /> New experiment
          </Button>
        }
      />
      <div className="tabs">
        {[
          ["", "Run history"],
          ["leaderboard", "Leaderboard"],
          ["comparison", "Compare runs"],
        ].map(([key, title]) => (
          <Button
            className={tab === key ? "active" : ""}
            key={key}
            onClick={() => context.go("experiments", key)}
          >
            {title}
            {key === "comparison" && picked.length > 0 ? ` (${picked.length})` : ""}
          </Button>
        ))}
      </div>
      {tab === "leaderboard" ? (
        <Leaderboard open={context.openRun} theme={context.theme} />
      ) : tab === "comparison" ? (
        <>
          <Card title="Select completed runs" action={<GitCompareArrows size={17} />}>
            <div className="card-body checks">
              {complete.data?.items.map((run) => (
                <label key={run.id} className="check">
                  <input
                    type="checkbox"
                    checked={picked.includes(run.id)}
                    onChange={() => pick(run.id)}
                  />
                  {run.name}
                </label>
              ))}
            </div>
          </Card>
          <Compare ids={picked} theme={context.theme} />
        </>
      ) : (
        <Card title="Experiment history" note={`${runs.data?.total ?? 0} matching runs`}>
          <div className="card-body toolbar wrap">
            <label className="search-field">
              <Search size={15} />
              <input
                aria-label="Search experiments"
                placeholder="Search runs"
                value={query}
                onChange={(event) => {
                  setQuery(event.target.value);
                  setPage(0);
                }}
              />
            </label>
            <Select
              value={task}
              options={tasks}
              placeholder="All tasks"
              onChange={(value) => {
                setTask(value);
                setPage(0);
              }}
            />
            <Select
              value={status}
              options={["queued", "running", "completed", "failed", "cancelled"]}
              placeholder="All statuses"
              onChange={(value) => {
                setStatus(value);
                setPage(0);
              }}
            />
            <Select
              value={version}
              options={[...new Set(complete.data?.items.map((row) => row.config.version))].map((id) => [
                id,
                id.slice(0, 8),
              ])}
              placeholder="All dataset versions"
              onChange={(value) => {
                setVersion(value);
                setPage(0);
              }}
            />
            <Select
              value={sort}
              options={[
                ["latest", "Newest"],
                ["name", "Name"],
                ["time", "Duration"],
              ]}
              onChange={setSort}
            />
          </div>
          <ErrorBox error={runs.error} />
          {runs.data ? (
            <>
              <RunTable runs={visible} open={context.openRun} onCompare={pick} />
              <Pager page={page} total={runs.data.total} size={15} setPage={setPage} />
            </>
          ) : (
            <Pending />
          )}
        </Card>
      )}
    </div>
  );
}

function Leaderboard({ open, theme }: { open: (id: string) => void; theme: string }) {
  const groups = useApi<Run[][]>("/leaderboard", 3000);
  const [group, setGroup] = useState("0");
  const [requested, setMetric] = useState("");
  const rows = groups.data?.[Number(group)] ?? [];
  const metrics = Object.keys(rows[0]?.cross_validation ?? {})
    .filter((key) => rows.every((run) => run.cross_validation?.[key]))
    .sort();
  const metric = metrics.includes(requested)
    ? requested
    : metrics.includes("f1_macro")
      ? "f1_macro"
      : metrics.includes("rmse")
        ? "rmse"
        : metrics[0];
  const sorted = rows
    .slice()
    .sort(
      (a, b) =>
        (minimize.includes(metric) ? 1 : -1) *
        ((a.cross_validation?.[metric]?.mean ?? 0) - (b.cross_validation?.[metric]?.mean ?? 0)),
    );
  return (
    <div className="stack">
      <ErrorBox error={groups.error} />
      <Card
        title="Cross-validation leaderboard"
        note="Each group uses the same dataset version, target and evaluation partitions."
        action={
          groups.data?.length ? (
            <div className="actions">
              <Select
                value={group}
                onChange={setGroup}
                options={groups.data.map((items, index) => [
                  String(index),
                  `${pretty(items[0].config.task)} · ${items[0].config.version.slice(0, 8)} · group ${index + 1}`,
                ])}
              />
              <Select value={metric} onChange={setMetric} options={metrics} />
            </div>
          ) : undefined
        }
      >
        {!sorted.length ? (
          <Empty title="Complete a cross-validation run to populate the leaderboard" />
        ) : (
          <>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Run</th>
                    <th>Algorithm</th>
                    <th>{pretty(metric)} mean</th>
                    <th>Std. deviation</th>
                    <th>Training time</th>
                  </tr>
                </thead>
                <tbody>
                  {sorted.map((run, i) => (
                    <tr key={run.id}>
                      <td>
                        <Badge>{i + 1}</Badge>
                      </td>
                      <td>
                        <button className="text-button" onClick={() => open(run.id)}>
                          {run.name}
                        </button>
                      </td>
                      <td>{run.config.algorithm}</td>
                      <td>{display(run.cross_validation?.[metric]?.mean)}</td>
                      <td>{display(run.cross_validation?.[metric]?.std)}</td>
                      <td>{display(run.duration)} s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Chart
              theme={theme}
              data={[
                {
                  type: "bar",
                  x: sorted.map((run) => run.name),
                  y: sorted.map((run) => run.cross_validation?.[metric]?.mean),
                  error_y: {
                    type: "data",
                    array: sorted.map((run) => run.cross_validation?.[metric]?.std),
                  },
                  marker: { color: sorted.map((_, i) => colors[i % colors.length]) },
                },
              ]}
            />
          </>
        )}
      </Card>
    </div>
  );
}

export function Compare({ ids, theme }: { ids: string[]; theme: string }) {
  const key = ids.join(",");
  // Comparison takes an ordered JSON payload; the first experiment is the baseline.
  const comparison = useComparison(key, ids.length);
  if (ids.length < 2) return <Empty title="Select at least two completed experiments" />;
  return (
    <div className="stack">
      <ErrorBox error={comparison.error} />
      {!comparison.data && !comparison.error && <Pending />}
      {comparison.data?.comparisons.map((row, i) => {
        const base = comparison.data!.experiments[0],
          variant = comparison.data!.experiments[i + 1];
        const metrics = Object.entries(row.metrics);
        const primary = metrics.find(([name]) => ["f1_macro", "rmse"].includes(name));
        return (
          <Card
            key={row.id}
            title={`${base.name} → ${variant.name}`}
            note={row.compatible ? "Evaluation partitions match" : "Non-equivalent evaluation protocols"}
            action={
              <Badge status={row.compatible ? "completed" : "failed"}>
                {row.compatible ? "Comparable" : "Incompatible"}
              </Badge>
            }
          >
            <div className="card-body stack">
              {primary && (
                <p className="observation">
                  {pretty(primary[0])} changed by {display(primary[1].absolute)} (
                  {display(primary[1].relative_percent)}%). Training time changed by{" "}
                  {display(row.duration_difference)} s.
                </p>
              )}
              {metrics.length > 0 && (
                <>
                  <DataTable
                    columns={["metric", "baseline", "variant", "absolute", "relative %", "direction"]}
                    rows={metrics.map(([key, value]) => ({
                      metric: pretty(key),
                      baseline: value.baseline,
                      variant: value.variant,
                      absolute: value.absolute,
                      "relative %": value.relative_percent,
                      direction:
                        value.improved === null ? "No change" : value.improved ? "Improved" : "Degraded",
                    }))}
                  />
                  <div className="fields two">
                    <Chart
                      theme={theme}
                      data={[
                        {
                          type: "bar",
                          x: metrics.map(([name]) => name),
                          y: metrics.map(([, value]) => value.absolute),
                          marker: {
                            color: metrics.map(([, value]) => (value.improved ? colors[1] : colors[0])),
                          },
                        },
                      ]}
                    />
                    <Chart
                      theme={theme}
                      data={Object.entries(row.fold_deltas)
                        .filter(([name]) => ["f1_macro", "rmse", "accuracy", "mae"].includes(name))
                        .map(([name, y]) => ({
                          type: "scatter",
                          mode: "lines+markers",
                          name,
                          x: y.map((_, index) => index + 1),
                          y,
                        }))}
                      layout={{ xaxis: { title: { text: "Evaluation fold" } } }}
                    />
                  </div>
                </>
              )}
              <DataTable
                columns={["setting", "baseline", "variant"]}
                rows={Object.entries(row.configuration).map(([key, [left, right]]) => ({
                  setting: pretty(key),
                  baseline: display(left),
                  variant: display(right),
                }))}
              />
              {row.compatible && (
                <div className="actions">
                  <LinkButton
                    href={API + `/experiments/${variant.id}/export?baseline=${base.id}`}
                    download
                  >
                    Export comparison
                  </LinkButton>
                  <LinkButton
                    href={API + `/experiments/${variant.id}/export?baseline=${base.id}&format=zip`}
                    download
                  >
                    Reproduction bundle
                  </LinkButton>
                </div>
              )}
            </div>
          </Card>
        );
      })}
    </div>
  );
}

import { useQuery } from "@tanstack/react-query";
function useComparison(key: string, length: number) {
  return useQuery({
    queryKey: ["compare", key],
    queryFn: () => request<Comparison>("/compare", "POST", key.split(",")),
    enabled: length >= 2,
  });
}

type Sample = {
  sample_id: number;
  actual: Row[string];
  predicted: Row[string];
  confidence: number | null;
  error: number;
  fold: number;
  features: Row;
};
type Embedding = {
  points: { cluster: number; sample_id: number; coordinates: number[] }[];
  total: number;
  sizes: Record<string, number>;
};
export function RunDetail({ id, context }: { id: string; context: Context }) {
  const run = useApi<Run>(`/experiments/${id}`, 2000);
  const item = run.data;
  const [tab, setTab] = useState("results");
  const [error, setError] = useState<unknown>();
  const [name, setName] = useState("");
  const [notes, setNotes] = useState("");
  const [tags, setTags] = useState("");
  const [remove, setRemove] = useState(false);
  if (!item) return run.error ? <ErrorBox error={run.error} /> : <Pending />;
  const current = item;
  return (
    <div className="stack">
      <Heading
        title={item.name}
        subtitle={`${item.config.algorithm} · ${pretty(item.config.task)} · ${shortDate(item.created)}`}
        actions={
          <>
            <Badge status={item.status}>{pretty(item.status)}</Badge>
            <Button
              onClick={() =>
                request<Run>(`/experiments/${id}/rerun`, "POST")
                  .then((value) => {
                    context.notify("New run queued");
                    context.openRun(value.id);
                  })
                  .catch(setError)
              }
            >
              Re-run
            </Button>
            <Button onClick={() => context.trainFrom(item.config)}>Duplicate config</Button>
          </>
        }
      />
      <ErrorBox error={error ?? item.error} />
      <div className="tabs">
        {["results", "errors", "configuration"].map((key) => (
          <Button
            disabled={
              key === "errors" && (item.config.task === "clustering" || item.status !== "completed")
            }
            key={key}
            className={tab === key ? "active" : ""}
            onClick={() => setTab(key)}
          >
            {key === "errors" ? "Error analysis" : pretty(key)}
          </Button>
        ))}
      </div>
      {tab === "configuration" && (
        <Card title="Configuration and notes">
          <div className="card-body stack">
            <pre className="log">{JSON.stringify(item.config, null, 2)}</pre>
            <div className="fields two">
              <Field title="Display name">
                <input
                  value={name}
                  placeholder={item.name}
                  onChange={(event) => setName(event.target.value)}
                />
              </Field>
              <Field title="Tags (comma-separated)">
                <input
                  value={tags}
                  placeholder={item.tags.join(", ")}
                  onChange={(event) => setTags(event.target.value)}
                />
              </Field>
            </div>
            <Field title="Notes">
              <textarea
                value={notes}
                placeholder={item.notes || "Add notes"}
                onChange={(event) => setNotes(event.target.value)}
              />
            </Field>
            <div className="actions">
              <Button
                onClick={() =>
                  request(`/experiments/${id}`, "PATCH", {
                    name: name || current.name,
                    notes: notes || current.notes,
                    tags: tags ? tags.split(",").map((value) => value.trim()) : current.tags,
                  })
                    .then(() => context.notify("Experiment metadata saved"))
                    .catch(setError)
                }
              >
                Save metadata
              </Button>
              <Button onClick={() => setRemove(true)}>Delete run</Button>
              {remove && (
                <Button
                  onClick={() =>
                    request(`/experiments/${id}`, "DELETE")
                      .then(() => {
                        context.notify("Run deleted");
                        context.go("experiments");
                      })
                      .catch(setError)
                  }
                >
                  Confirm delete
                </Button>
              )}
            </div>
          </div>
        </Card>
      )}
      {tab === "errors" && <ErrorAnalysis item={item} theme={context.theme} />}
      {tab === "results" && (
        <>
          <JobPanel id={item.job} onUpdate={context.refresh} />
          {item.metrics && (
            <Card
              title="Evaluation results"
              note={item.warning}
              action={item.duration !== undefined && <Badge>{display(item.duration)} s</Badge>}
            >
              <div className="card-body stack">
                <Metrics values={item.metrics} />
                <div className="actions">
                  <LinkButton href={API + `/experiments/${id}/export?format=ipynb`} download>
                    <Download size={15} /> Notebook
                  </LinkButton>
                  <LinkButton href={API + `/experiments/${id}/export?format=zip`} download>
                    Notebook + data
                  </LinkButton>
                  <LinkButton href={API + `/experiments/${id}/export`} download>
                    Run export
                  </LinkButton>
                  <Button onClick={() => context.go("models", id)}>Register model</Button>
                </div>
              </div>
            </Card>
          )}
          {item.confusion && (
            <Card title="Classification diagnostics">
              <div className="card-body fields two">
                <Chart
                  theme={context.theme}
                  data={(item.curves ?? []).map((curve) => ({
                    type: "scatter",
                    mode: "lines",
                    name: String(curve.label),
                    x: curve.fpr,
                    y: curve.tpr,
                  }))}
                  layout={{
                    xaxis: { title: { text: "False positive rate" } },
                    yaxis: { title: { text: "True positive rate" } },
                  }}
                />
                <Chart
                  theme={context.theme}
                  data={(item.curves ?? []).map((curve) => ({
                    type: "scatter",
                    mode: "lines",
                    name: String(curve.label),
                    x: curve.recall,
                    y: curve.precision,
                  }))}
                  layout={{
                    xaxis: { title: { text: "Recall" } },
                    yaxis: { title: { text: "Precision" } },
                  }}
                />
                {item.report && <pre className="log">{JSON.stringify(item.report, null, 2)}</pre>}
              </div>
            </Card>
          )}
          {item.cross_validation && Object.keys(item.cross_validation).length > 0 && (
            <Card title="Fold scores">
              <DataTable
                columns={[
                  "metric",
                  "mean",
                  "standard deviation",
                  ...(item.folds ?? []).map((_, i) => `fold ${i + 1}`),
                ]}
                rows={Object.entries(item.cross_validation).map(([name, score]) => ({
                  metric: pretty(name),
                  mean: score.mean,
                  "standard deviation": score.std,
                  ...Object.fromEntries(
                    (item.folds ?? []).map((fold, i) => [`fold ${i + 1}`, fold[name] ?? null]),
                  ),
                }))}
              />
            </Card>
          )}
          {item.config.task === "clustering" && item.status === "completed" && (
            <ClusterResults item={item} theme={context.theme} />
          )}
          {item.baseline && item.status === "completed" && (
            <Compare ids={[item.baseline, id]} theme={context.theme} />
          )}
        </>
      )}
    </div>
  );
}

function ErrorAnalysis({ item, theme }: { item: Run; theme: string }) {
  const [actual, setActual] = useState("");
  const [predicted, setPredicted] = useState("");
  const [errors, setErrors] = useState(false);
  const [confidence, setConfidence] = useState("");
  const [group, setGroup] = useState("");
  const [groupValue, setGroupValue] = useState("");
  const [page, setPage] = useState(0);
  const params = new URLSearchParams({ page: String(page), size: "15", errors: String(errors) });
  if (actual) params.set("actual", actual);
  if (predicted) params.set("predicted", predicted);
  if (confidence) params.set("confidence", confidence);
  if (group && groupValue) {
    params.set("group", group);
    params.set("group_value", groupValue);
  }
  const samples = useApi<Page<Sample>>(`/experiments/${item.id}/samples?${params}`);
  const regression = useApi<Page<Sample>>(
    item.config.task === "regression" ? `/experiments/${item.id}/samples?size=500` : null,
  );
  const labels = item.classes ?? [];
  return (
    <div className="stack">
      {item.confusion && (
        <Card title="Confusion matrix" note="Choose a cell to filter evaluated samples.">
          <div className="card-body table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Actual / predicted</th>
                  {labels.map((label) => (
                    <th key={String(label)}>{String(label)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {item.confusion.map((row, i) => (
                  <tr key={i}>
                    <th>{String(labels[i])}</th>
                    {row.map((count, j) => (
                      <td key={j}>
                        <Button
                          className={
                            actual === String(labels[i]) && predicted === String(labels[j])
                              ? "active"
                              : ""
                          }
                          onClick={() => {
                            setActual(String(labels[i]));
                            setPredicted(String(labels[j]));
                            setErrors(false);
                            setPage(0);
                          }}
                        >
                          {count}
                        </Button>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
      {regression.data && (
        <div className="fields two">
          <Card title="Predicted vs. actual">
            <Chart
              theme={theme}
              data={[
                {
                  type: "scatter",
                  mode: "markers",
                  x: regression.data.items.map((row) => row.actual),
                  y: regression.data.items.map((row) => row.predicted),
                },
              ]}
            />
          </Card>
          <Card title="Residual distribution">
            <Chart
              theme={theme}
              data={[
                {
                  type: "histogram",
                  x: regression.data.items.map((row) => Number(row.actual) - Number(row.predicted)),
                },
              ]}
            />
          </Card>
        </div>
      )}
      <Card
        title="Evaluation samples"
        action={
          <LinkButton href={API + `/experiments/${item.id}/samples?${params}&export=true`} download>
            Export CSV
          </LinkButton>
        }
      >
        <div className="card-body actions">
          <Button
            onClick={() => {
              setActual("");
              setPredicted("");
              setErrors(false);
              setPage(0);
            }}
          >
            Clear cell filter
          </Button>
          <label className="check">
            <input
              type="checkbox"
              checked={errors}
              onChange={(event) => {
                setErrors(event.target.checked);
                setPage(0);
              }}
            />{" "}
            Errors only
          </label>
          {labels.length > 0 && (
            <input
              aria-label="Maximum confidence"
              type="number"
              placeholder="Max confidence"
              min={0}
              max={1}
              step=".05"
              value={confidence}
              onChange={(event) => {
                setConfidence(event.target.value);
                setPage(0);
              }}
            />
          )}
          <Select
            value={group}
            onChange={(name) => {
              setGroup(name);
              setPage(0);
            }}
            options={item.config.features.map((name) => [name, name])}
            placeholder="Group by feature"
          />
          {group && (
            <input
              aria-label="Group value"
              placeholder="Group value"
              value={groupValue}
              onChange={(event) => {
                setGroupValue(event.target.value);
                setPage(0);
              }}
            />
          )}
        </div>
        <ErrorBox error={samples.error} />
        {samples.data && (
          <>
            <DataTable
              columns={[
                "sample_id",
                "fold",
                "actual",
                "predicted",
                "error",
                "confidence",
                ...item.config.features,
              ]}
              rows={samples.data.items.map((row) => ({
                ...row.features,
                sample_id: row.sample_id,
                fold: row.fold,
                actual: row.actual,
                predicted: row.predicted,
                error: row.error,
                confidence: row.confidence,
              }))}
            />
            <Pager page={page} total={samples.data.total} size={15} setPage={setPage} />
          </>
        )}
      </Card>
    </div>
  );
}

function ClusterResults({ item, theme }: { item: Run; theme: string }) {
  const embedding = useApi<Embedding>(`/experiments/${item.id}/embedding`);
  if (!embedding.data) return <ErrorBox error={embedding.error} />;
  const points = embedding.data.points,
    three = item.config.dimensions === 3;
  return (
    <Card
      title={`${item.config.reduction.toUpperCase()} embedding`}
      note={`${points.length} displayed samples · ${embedding.data.total} total`}
      action={
        <LinkButton href={API + `/experiments/${item.id}/embedding?export=true`} download>
          Export points
        </LinkButton>
      }
    >
      <Chart
        theme={theme}
        height={390}
        data={Object.keys(embedding.data.sizes).map((cluster) => {
          const selected = points.filter((point) => String(point.cluster) === cluster);
          return {
            type: three ? "scatter3d" : "scatter",
            mode: "markers",
            name: cluster === "-1" ? "Noise" : `Cluster ${cluster}`,
            x: selected.map((p) => p.coordinates[0]),
            y: selected.map((p) => p.coordinates[1]),
            ...(three ? { z: selected.map((p) => p.coordinates[2]) } : {}),
            marker: { size: 5 },
            text: selected.map((p) => `Sample ${p.sample_id}`),
          };
        })}
      />
      {item.explained_variance?.length ? (
        <div className="card-body">
          <Metrics
            values={Object.fromEntries(
              item.explained_variance.map((value, i) => [
                `component ${i + 1} explained variance`,
                value,
              ]),
            )}
          />
          <details>
            <summary>Component loadings</summary>
            <pre className="log">{JSON.stringify(item.components, null, 2)}</pre>
          </details>
        </div>
      ) : null}
    </Card>
  );
}

const factors = [
  "imputer",
  "scaler",
  "encoder",
  "selection",
  "polynomial",
  "features",
  "parameter",
  "algorithm",
];
export function Ablation({ context }: { context: Context }) {
  const runs = useApi<Page<Run>>("/experiments?status=completed&size=100", 2500);
  const [baseline, setBaseline] = useState("");
  const [factor, setFactor] = useState("scaler");
  const [value, setValue] = useState("");
  const [param, setParam] = useState("");
  const [paramValue, setParamValue] = useState<Row[string]>(null);
  const [name, setName] = useState("");
  const [variant, setVariant] = useState("");
  const [error, setError] = useState<unknown>();
  const supervised = runs.data?.items.filter((run) => run.config.task !== "clustering") ?? [];
  const item = supervised.find((run) => run.id === baseline);
  const catalog = useApi<Catalog>(item ? `/algorithms?task=${item.config.task}` : null);
  const specs = useApi<Record<string, Parameter>>(
    item
      ? `/parameters?task=${item.config.task}&algorithm=${encodeURIComponent(item.config.algorithm)}`
      : null,
  );
  const versions = useApi<{ columns: { name: string }[] }>(
    item ? `/versions/${item.config.version}` : null,
  );
  const tracked = useApi<Run>(variant ? `/experiments/${variant}` : null, 1200);
  const alternatives =
    factor === "features"
      ? (versions.data?.columns ?? [])
          .filter(
            (col) => ![item?.config.target, item?.config.group, item?.config.time].includes(col.name),
          )
          .map(
            (col) =>
              [
                col.name,
                `${item?.config.features.includes(col.name) ? "Remove" : "Add"} ${col.name}`,
              ] as [string, string],
          )
      : factor === "algorithm"
        ? (catalog.data?.algorithms ?? [])
            .filter((key) => key !== item?.config.algorithm)
            .map((key) => [key, key] as [string, string])
        : (catalog.data?.preprocessing[factor] ?? []);
  async function submit() {
    if (!item) return;
    try {
      const changed =
        factor === "features"
          ? item.config.features.includes(value)
            ? item.config.features.filter((key) => key !== value)
            : [...item.config.features, value]
          : factor === "parameter"
            ? paramValue
            : value;
      const run = await request<Run>("/ablations", "POST", {
        baseline,
        name: name || `${item.name} · ${pretty(factor)} variant`,
        factor,
        value: changed,
        parameter: param || null,
      });
      setVariant(run.id);
      setError(undefined);
      context.notify("Ablation variant queued");
    } catch (reason) {
      setError(reason);
    }
  }
  const variants = supervised.filter((run) => run.baseline === baseline);
  return (
    <div className="stack">
      <Heading
        title="Ablation Lab"
        subtitle="Change one decision and measure its effect on the same evaluation samples."
      />
      <ErrorBox error={error} />
      <div className="context-grid">
        <Card title="Design a controlled variant">
          <div className="card-body stack">
            <Field title="Baseline experiment">
              <Select
                value={baseline}
                onChange={(id) => {
                  setBaseline(id);
                  setVariant("");
                  setValue("");
                }}
                options={supervised.map((run) => [run.id, run.name])}
                placeholder="Select a completed supervised run"
              />
            </Field>
            <Field title="Factor to change">
              <Select
                value={factor}
                onChange={(key) => {
                  setFactor(key);
                  setValue("");
                  setParam("");
                }}
                options={factors}
              />
            </Field>
            {factor === "parameter" ? (
              <>
                <Field title="Hyperparameter">
                  <Select
                    value={param}
                    onChange={(key) => {
                      setParam(key);
                      setParamValue(item?.config.params[key] ?? specs.data?.[key]?.default ?? null);
                    }}
                    options={Object.keys(specs.data ?? {})}
                    placeholder="Select parameter"
                  />
                </Field>
                {param && specs.data?.[param] && (
                  <ParameterControl
                    title={param}
                    definition={specs.data[param]}
                    value={paramValue}
                    onChange={setParamValue}
                  />
                )}
              </>
            ) : (
              <Field title="Variant value">
                <Select
                  value={value}
                  onChange={setValue}
                  options={alternatives}
                  placeholder="Choose a change"
                />
              </Field>
            )}
            <Field title="Variant name">
              <input
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="Generated from the baseline if omitted"
              />
            </Field>
            <div>
              <Button
                variant="primary"
                disabled={!baseline || !(factor === "parameter" ? param : value)}
                onClick={() => void submit()}
              >
                <FlaskConical size={16} /> Run ablation
              </Button>
            </div>
          </div>
        </Card>
        <Card title="Baseline protocol">
          <div className="card-body stack">
            {item ? (
              <>
                <Badge>{item.config.algorithm}</Badge>
                <Metrics
                  values={{
                    validation: item.config.validation,
                    seed: item.config.seed,
                    features: item.config.features.length,
                    version: item.config.version.slice(0, 8),
                  }}
                />
              </>
            ) : (
              <Empty title="Select a baseline" />
            )}
            {variants.length > 0 && (
              <Field title="Saved variants">
                <Select
                  value={variant}
                  onChange={setVariant}
                  options={variants.map((run) => [run.id, run.name])}
                  placeholder="Choose a comparison"
                />
              </Field>
            )}
          </div>
        </Card>
      </div>
      {tracked.data && tracked.data.status !== "completed" && (
        <JobPanel id={tracked.data.job} onUpdate={context.refresh} />
      )}
      {tracked.data?.status === "completed" && (
        <Compare ids={[baseline, variant]} theme={context.theme} />
      )}
    </div>
  );
}
