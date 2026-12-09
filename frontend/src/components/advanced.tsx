"use client";
import { useState } from "react";
import { Box, Download, FileCode2, Play, Sparkles } from "lucide-react";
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
  Select,
  uploadForm,
  request,
  useApi,
} from "./common";
import { Chart, colors } from "./chart";
import type { Config, Job, JobResult, Model, Page, Parameter, Row, Run, Scalar } from "./types";
import type { Context } from "./workspace";

function JobPicker({
  kind,
  value,
  setValue,
}: {
  kind: string;
  value: string;
  setValue: (value: string) => void;
}) {
  const jobs = useApi<Job[]>(`/jobs?kind=${kind}`, 2000);
  return (
    <Field title="Saved jobs">
      <Select
        value={value}
        onChange={setValue}
        options={(jobs.data ?? []).map((job) => [
          job.id,
          `${job.name} · ${job.status} · ${job.id.slice(0, 8)}`,
        ])}
        placeholder="Select a job"
      />
    </Field>
  );
}

type Shap = {
  experiment: string;
  features: string[];
  values: (number | number[])[][];
  base_values: (number | number[])[];
  sample_ids: number[];
  classes: Scalar[];
  importance: Record<string, number>;
  permutation: Record<string, number>;
  evaluation_note: string;
};
export function Explain({ context }: { context: Context }) {
  const runs = useApi<Page<Run>>("/experiments?status=completed&size=100");
  const [selected, setSelected] = useState("");
  const [limit, setLimit] = useState(12);
  const [sampleId, setSampleId] = useState("");
  const [id, setId] = useState("");
  const [row, setRow] = useState("0");
  const [classIndex, setClassIndex] = useState("0");
  const [error, setError] = useState<unknown>();
  const job = useApi<JobResult<Shap>>(id ? `/jobs/${id}` : null, 1200);
  const result = job.data?.result;
  const supervised = runs.data?.items.filter((run) => run.config.task !== "clustering") ?? [];
  async function run() {
    try {
      const queued = await request<Job>("/explain", "POST", {
        experiment: selected,
        samples: limit,
        sample_id: sampleId ? Number(sampleId) : null,
      });
      setId(queued.id);
      setRow("0");
      setClassIndex("0");
      setError(undefined);
      context.notify("Explanation queued");
    } catch (reason) {
      setError(reason);
    }
  }
  const scores = result?.values[Number(row)] ?? [];
  const output = (value: number | number[] | undefined) =>
    Array.isArray(value) ? (value[Number(classIndex)] ?? 0) : (value ?? 0);
  const importance = Object.entries(result?.importance ?? {})
    .sort((a, b) => a[1] - b[1])
    .slice(-15);
  const local =
    result?.features
      .map((name, i) => ({ name, value: output(scores[i]) }))
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
      .slice(0, 15) ?? [];
  return (
    <div className="stack">
      <Heading
        title="Explainability"
        subtitle="Inspect SHAP feature contributions and permutation importance for supervised models."
      />
      <ErrorBox error={error} />
      <div className="context-grid">
        <Card title="Compute explanation">
          <div className="card-body stack">
            <Field title="Experiment">
              <Select
                value={selected}
                onChange={setSelected}
                options={supervised.map((item) => [item.id, item.name])}
                placeholder="Select a supervised run"
              />
            </Field>
            <div className="fields two">
              <Field title="Sample limit">
                <input
                  type="number"
                  min={1}
                  max={30}
                  value={limit}
                  onChange={(event) => setLimit(Number(event.target.value))}
                />
              </Field>
              <Field
                title="Specific sample ID"
                help="Optional. Use an evaluated sample ID from error analysis."
              >
                <input
                  type="number"
                  min={0}
                  value={sampleId}
                  onChange={(event) => setSampleId(event.target.value)}
                />
              </Field>
            </div>
            <div>
              <Button variant="primary" disabled={!selected} onClick={() => void run()}>
                <Sparkles size={16} /> Compute SHAP
              </Button>
            </div>
          </div>
        </Card>
        <Card title="Explanation history">
          <div className="card-body">
            <JobPicker
              kind="explain"
              value={id}
              setValue={(value) => {
                setId(value);
                setRow("0");
                setClassIndex("0");
              }}
            />
          </div>
        </Card>
      </div>
      {id && <JobPanel id={id} onUpdate={context.refresh} />}
      {result && (
        <>
          <div className="fields two">
            <Card
              title="Global SHAP importance"
              note="Mean absolute attribution on selected evaluation rows"
            >
              <Chart
                theme={context.theme}
                data={[
                  {
                    type: "bar",
                    orientation: "h",
                    x: importance.map(([, value]) => value),
                    y: importance.map(([name]) => name),
                  },
                ]}
              />
            </Card>
            <Card title="Permutation importance" note="Change in measured score after feature shuffling">
              <Chart
                theme={context.theme}
                data={[
                  {
                    type: "bar",
                    x: Object.keys(result.permutation),
                    y: Object.values(result.permutation),
                    marker: { color: colors[1] },
                  },
                ]}
              />
            </Card>
          </div>
          <Card title="SHAP attribution summary">
            <Chart
              theme={context.theme}
              data={[
                {
                  type: "scatter",
                  mode: "markers",
                  name: "SHAP values",
                  x: result.values.flatMap((sample) =>
                    importance.map(([feature]) => output(sample[result.features.indexOf(feature)])),
                  ),
                  y: result.values.flatMap((_, i) =>
                    importance.map((_, j) => j + (((i * 13) % 11) - 5) / 35),
                  ),
                  text: result.values.flatMap((_, i) =>
                    importance.map(([feature]) => `${feature} · sample ${result.sample_ids[i]}`),
                  ),
                  marker: { color: colors[0], opacity: 0.72, size: 7 },
                },
              ]}
              layout={{
                yaxis: {
                  tickmode: "array",
                  tickvals: importance.map((_, i) => i),
                  ticktext: importance.map(([name]) => name),
                },
                xaxis: { title: { text: "SHAP contribution" } },
              }}
            />
          </Card>
          <Card
            title="Local explanation"
            note="Waterfall of the largest transformed-feature contributions"
            action={
              <div className="actions">
                <Select
                  value={row}
                  onChange={setRow}
                  options={result.sample_ids.map((sample, index) => [String(index), `Sample ${sample}`])}
                />
                {result.classes.length > 0 && (
                  <Select
                    value={classIndex}
                    onChange={setClassIndex}
                    options={result.classes.map((label, index) => [String(index), `Class ${label}`])}
                  />
                )}
              </div>
            }
          >
            <Chart
              theme={context.theme}
              data={[
                {
                  type: "waterfall",
                  x: ["Base", ...local.map((point) => point.name), "Other", "Output"],
                  measure: ["absolute", ...local.map(() => "relative"), "relative", "total"],
                  y: [
                    output(result.base_values[Number(row)]),
                    ...local.map((point) => point.value),
                    scores.reduce<number>((sum, value) => sum + output(value), 0) -
                      local.reduce((sum, point) => sum + point.value, 0),
                    0,
                  ],
                },
              ]}
            />
            <div className="card-body muted">{result.evaluation_note}</div>
          </Card>
        </>
      )}
      {job.data && ["failed", "cancelled"].includes(job.data.status) && (
        <Button
          onClick={() =>
            request<Job>(`/jobs/${id}/retry`, "POST")
              .then((next) => setId(next.id))
              .catch(setError)
          }
        >
          Retry explanation
        </Button>
      )}
    </div>
  );
}

type StudyResult = {
  trials: { number: number; value: number | null; params: Record<string, Scalar>; state: string }[];
  best_params: Record<string, Scalar>;
  best_value: number;
  metric: string;
  importance: Record<string, number>;
  config: Config;
};
export function Optimize({ context }: { context: Context }) {
  const runs = useApi<Page<Run>>("/experiments?status=completed&size=100");
  const eligible =
    runs.data?.items.filter((run) => run.config.task !== "clustering" && (run.folds?.length ?? 0) > 1) ??
    [];
  const [baseline, setBaseline] = useState("");
  const [metric, setMetric] = useState("");
  const [space, setSpace] = useState("");
  const [trials, setTrials] = useState(6);
  const [timeout, setTimeoutSeconds] = useState(90);
  const [id, setId] = useState("");
  const [error, setError] = useState<unknown>();
  const current = eligible.find((run) => run.id === baseline);
  const parameters = useApi<Record<string, Parameter>>(
    current
      ? `/parameters?task=${current.config.task}&algorithm=${encodeURIComponent(current.config.algorithm)}`
      : null,
  );
  const job = useApi<JobResult<StudyResult>>(id ? `/jobs/${id}` : null, 1300);
  const result = job.data?.result;
  const options = Object.keys(current?.cross_validation ?? {}).sort();
  const objective =
    metric ||
    (options.includes("f1_macro") ? "f1_macro" : options.includes("rmse") ? "rmse" : options[0]);
  async function start() {
    try {
      const queued = await request<Job>("/optimize", "POST", {
        baseline,
        metric: objective,
        search: JSON.parse(space),
        trials,
        timeout,
      });
      setId(queued.id);
      setError(undefined);
      context.notify("Optuna study queued");
    } catch (reason) {
      setError(reason);
    }
  }
  return (
    <div className="stack">
      <Heading
        title="Optuna optimization"
        subtitle="Search hyperparameters using cross-validation scores and preserve the original run."
      />
      <ErrorBox error={error} />
      <div className="context-grid">
        <Card title="Study configuration">
          <div className="card-body stack">
            <Field title="Cross-validation baseline">
              <Select
                value={baseline}
                onChange={(value) => {
                  setBaseline(value);
                  setMetric("");
                }}
                options={eligible.map((run) => [run.id, run.name])}
                placeholder="Select a cross-validation run"
              />
            </Field>
            <Field title="Objective">
              <Select
                value={objective ?? ""}
                onChange={setMetric}
                options={options}
                placeholder="Select metric"
              />
            </Field>
            <Field
              title="Search space (JSON)"
              help={`Available parameters · ${Object.keys(parameters.data ?? {}).join(", ")}`}
            >
              <textarea
                value={space}
                onChange={(event) => setSpace(event.target.value)}
                placeholder={'{"C":[0.1,1,10]}'}
              />
            </Field>
            <div className="fields two">
              <Field title="Trials">
                <input
                  type="number"
                  min={1}
                  max={30}
                  value={trials}
                  onChange={(event) => setTrials(Number(event.target.value))}
                />
              </Field>
              <Field title="Timeout (seconds)">
                <input
                  type="number"
                  min={1}
                  max={600}
                  value={timeout}
                  onChange={(event) => setTimeoutSeconds(Number(event.target.value))}
                />
              </Field>
            </div>
            <div>
              <Button
                variant="primary"
                disabled={!baseline || !space || !objective}
                onClick={() => void start()}
              >
                <Play size={16} /> Start study
              </Button>
            </div>
          </div>
        </Card>
        <Card title="Study history">
          <div className="card-body">
            <JobPicker kind="optimize" value={id} setValue={setId} />
          </div>
        </Card>
      </div>
      {id && <JobPanel id={id} onUpdate={context.refresh} />}
      {result && (
        <Card
          title="Study results"
          action={
            <Button
              onClick={() =>
                context.trainFrom({ ...result.config, name: `${result.config.name} · tuned` })
              }
            >
              Open best configuration
            </Button>
          }
        >
          <div className="card-body stack">
            <Metrics values={{ [result.metric]: result.best_value, ...result.best_params }} />
            <div className="fields two">
              <Chart
                theme={context.theme}
                data={[
                  {
                    type: "scatter",
                    mode: "lines+markers",
                    x: result.trials.map((trial) => trial.number + 1),
                    y: result.trials.map((trial) => trial.value),
                  },
                ]}
                layout={{
                  xaxis: { title: { text: "Trial" } },
                  yaxis: { title: { text: result.metric } },
                }}
              />
              {Object.keys(result.importance).length > 0 && (
                <Chart
                  theme={context.theme}
                  data={[
                    {
                      type: "bar",
                      x: Object.keys(result.importance),
                      y: Object.values(result.importance),
                    },
                  ]}
                />
              )}
            </div>
            <DataTable
              columns={["trial", "score", "state", "parameters"]}
              rows={result.trials.map((trial) => ({
                trial: trial.number + 1,
                score: trial.value,
                state: trial.state,
                parameters: JSON.stringify(trial.params),
              }))}
            />
          </div>
        </Card>
      )}
      {job.data && ["failed", "cancelled"].includes(job.data.status) && (
        <Button
          onClick={() =>
            request<Job>(`/jobs/${id}/retry`, "POST")
              .then((next) => setId(next.id))
              .catch(setError)
          }
        >
          Retry study
        </Button>
      )}
    </div>
  );
}

export function Registry({ context, source }: { context: Context; source: string }) {
  const models = useApi<Model[]>("/models");
  const runs = useApi<Page<Run>>("/experiments?status=completed&size=100");
  const [run, setRun] = useState(source);
  const [name, setName] = useState("");
  const [notes, setNotes] = useState("");
  const [tags, setTags] = useState("");
  const [selected, setSelected] = useState<string[]>([]);
  const [remove, setRemove] = useState("");
  const [error, setError] = useState<unknown>();
  async function submit() {
    try {
      await request(`/models?experiment_id=${run}`, "POST", {
        name,
        notes,
        tags: tags ? tags.split(",").map((value) => value.trim()) : [],
      });
      setName("");
      context.notify("Model registered");
    } catch (reason) {
      setError(reason);
    }
  }
  return (
    <div className="stack">
      <Heading
        title="Model registry"
        subtitle="Version and inspect trusted pipelines from completed experiments."
      />
      <ErrorBox error={error} />
      <div className="context-grid">
        <Card title="Registered models" action={<Box size={17} />}>
          {models.data?.length ? (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Compare</th>
                    <th>Model</th>
                    <th>Estimator</th>
                    <th>Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {models.data.map((model) => (
                    <tr key={model.id}>
                      <td>
                        <input
                          aria-label={`Compare ${model.name}`}
                          type="checkbox"
                          checked={selected.includes(model.id)}
                          onChange={() =>
                            setSelected(
                              selected.includes(model.id)
                                ? selected.filter((id) => id !== model.id)
                                : [...selected, model.id],
                            )
                          }
                        />
                      </td>
                      <td>
                        <button
                          className="text-button"
                          onClick={() => context.openRun(model.experiment)}
                        >
                          {model.name}
                        </button>{" "}
                        <Badge>v{model.version_number}</Badge>
                      </td>
                      <td>{model.algorithm}</td>
                      <td>
                        <Badge status={model.status}>{model.status}</Badge>
                      </td>
                      <td>
                        <div className="actions">
                          <Button
                            disabled={model.status !== "ready"}
                            onClick={() => context.go("predict", model.id)}
                          >
                            Predict
                          </Button>
                          <LinkButton href={API + `/models/${model.id}/artifact`} download>
                            <Download size={14} />
                          </LinkButton>
                          {model.status === "ready" && (
                            <Button
                              onClick={() =>
                                request(`/models/${model.id}/archive`, "POST")
                                  .then(() => context.notify("Model archived"))
                                  .catch(setError)
                              }
                            >
                              Archive
                            </Button>
                          )}
                          {remove === model.id ? (
                            <Button
                              onClick={() =>
                                request(`/models/${model.id}`, "DELETE")
                                  .then(() => {
                                    setRemove("");
                                    context.notify("Model removed");
                                  })
                                  .catch(setError)
                              }
                            >
                              Confirm delete
                            </Button>
                          ) : (
                            <Button onClick={() => setRemove(model.id)}>Delete</Button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty title="No registered models" />
          )}
        </Card>
        <Card title="Register a model">
          <div className="card-body stack">
            <Field title="Completed experiment">
              <Select
                value={run}
                onChange={setRun}
                options={(runs.data?.items ?? []).map((row) => [row.id, row.name])}
                placeholder="Select experiment"
              />
            </Field>
            <Field title="Model name">
              <input value={name} onChange={(event) => setName(event.target.value)} />
            </Field>
            <Field title="Description">
              <textarea value={notes} onChange={(event) => setNotes(event.target.value)} />
            </Field>
            <Field title="Tags (comma-separated)">
              <input value={tags} onChange={(event) => setTags(event.target.value)} />
            </Field>
            <div>
              <Button variant="primary" disabled={!run || !name.trim()} onClick={() => void submit()}>
                Register pipeline
              </Button>
            </div>
          </div>
        </Card>
      </div>
      {selected.length > 0 && (
        <div className="fields two">
          {models.data
            ?.filter((model) => selected.includes(model.id))
            .map((model) => (
              <Card key={model.id} title={`${model.name} v${model.version_number}`} note={model.notes}>
                <div className="card-body stack">
                  <Metrics values={model.metrics} />
                  <p className="muted">Dataset version · {model.dataset_version.slice(0, 8)}</p>
                  <pre className="log">{JSON.stringify(model.schema, null, 2)}</pre>
                </div>
              </Card>
            ))}
        </div>
      )}
    </div>
  );
}

type Prediction = {
  predictions: { prediction: Scalar; probabilities: { label: Scalar; probability: number }[] }[];
  latency_ms: number;
};
type Batch = Page<Row> & { latency_ms: number };
export function Predict({ context, source }: { context: Context; source: string }) {
  const models = useApi<Model[]>("/models");
  const [modelId, setModel] = useState(source);
  const [values, setValues] = useState<Row>({});
  const [result, setResult] = useState<Prediction>();
  const [batch, setBatch] = useState<Batch>();
  const [file, setFile] = useState<File>();
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const model = models.data?.find((row) => row.id === modelId && row.status === "ready");
  function reset(next: string) {
    setModel(next);
    setValues({});
    setResult(undefined);
    setBatch(undefined);
    setError(undefined);
  }
  async function predict(batched: boolean) {
    setBusy(true);
    setError(undefined);
    try {
      if (batched && file)
        setBatch(await request<Batch>(`/models/${modelId}/batch`, "POST", uploadForm(file)));
      if (!batched && model)
        setResult(
          await request<Prediction>(
            `/models/${modelId}/predict`,
            "POST",
            Object.fromEntries(Object.keys(model.schema).map((key) => [key, values[key] ?? null])),
          ),
        );
    } catch (reason) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  }
  async function download() {
    if (!file) return;
    try {
      const response = await fetch(API + `/models/${modelId}/batch?export=true`, {
        method: "POST",
        body: uploadForm(file),
      });
      if (!response.ok) throw new Error("Could not export predictions");
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = url;
      link.download = "predictions.csv";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    } catch (reason) {
      setError(reason);
    }
  }
  const prediction = result?.predictions[0];
  return (
    <div className="stack">
      <Heading
        title="Prediction playground"
        subtitle="Run single or batch inference with a saved preprocessing pipeline."
      />
      <ErrorBox error={error} />
      <Card title="Select a registered model">
        <div className="card-body">
          <Select
            value={modelId}
            onChange={reset}
            options={(models.data ?? [])
              .filter((model) => model.status === "ready")
              .map((model) => [model.id, `${model.name} · v${model.version_number}`])}
            placeholder="Select model"
          />
        </div>
      </Card>
      {model ? (
        <>
          <div className="context-grid">
            <Card title="Single prediction">
              <div className="card-body stack">
                <div className="fields two">
                  {Object.entries(model.schema).map(([name, feature]) => (
                    <Field key={name} title={name} help={feature.kind}>
                      {feature.kind === "boolean" ? (
                        <Select
                          value={display(values[name] ?? "")}
                          options={["true", "false"]}
                          onChange={(value) =>
                            setValues({ ...values, [name]: value === "" ? null : value === "true" })
                          }
                          placeholder="Missing"
                        />
                      ) : (
                        <>
                          <input
                            type={
                              feature.kind === "number"
                                ? "number"
                                : feature.kind === "datetime"
                                  ? "datetime-local"
                                  : "text"
                            }
                            step="any"
                            list={feature.options.length ? `options-${name}` : undefined}
                            value={String(values[name] ?? "")}
                            onChange={(event) =>
                              setValues({
                                ...values,
                                [name]:
                                  event.target.value === ""
                                    ? null
                                    : feature.kind === "number"
                                      ? Number(event.target.value)
                                      : event.target.value,
                              })
                            }
                          />
                          {feature.options.length > 0 && (
                            <datalist id={`options-${name}`}>
                              {feature.options.map((value) => (
                                <option key={value} value={value} />
                              ))}
                            </datalist>
                          )}
                        </>
                      )}
                    </Field>
                  ))}
                </div>
                <div>
                  <Button variant="primary" disabled={busy} onClick={() => void predict(false)}>
                    <Play size={15} /> Predict row
                  </Button>
                </div>
              </div>
            </Card>
            <Card title="Inference result">
              <div className="card-body stack">
                {prediction ? (
                  <>
                    <Metrics
                      values={{
                        prediction: prediction.prediction,
                        latency_ms: result?.latency_ms ?? null,
                      }}
                    />
                    {prediction.probabilities.length > 0 && (
                      <Chart
                        theme={context.theme}
                        height={180}
                        data={[
                          {
                            type: "bar",
                            x: prediction.probabilities.map((row) => String(row.label)),
                            y: prediction.probabilities.map((row) => row.probability),
                          },
                        ]}
                        layout={{ yaxis: { range: [0, 1] } }}
                      />
                    )}
                  </>
                ) : (
                  <Empty title="Run a prediction to see its result" />
                )}
              </div>
            </Card>
          </div>
          <Card title="Batch prediction" note="Upload a file with the same feature names as the model.">
            <div className="card-body stack">
              <input
                aria-label="Batch file"
                type="file"
                accept=".csv,.tsv,.xlsx,.xls,.parquet"
                onChange={(event) => {
                  setFile(event.target.files?.[0]);
                  setBatch(undefined);
                }}
              />
              <div className="actions">
                <Button disabled={!file || busy} onClick={() => void predict(true)}>
                  Predict batch
                </Button>
                {batch && <Button onClick={() => void download()}>Download CSV</Button>}
              </div>
              {batch && (
                <>
                  <Metrics values={{ predictions: batch.total, latency_ms: batch.latency_ms }} />
                  <DataTable rows={batch.items} columns={Object.keys(batch.items[0] ?? {})} />
                </>
              )}
            </div>
          </Card>
        </>
      ) : (
        <Empty title="Register and select a model to make predictions" />
      )}
    </div>
  );
}

export function Reports({ context }: { context: Context }) {
  const runs = useApi<Page<Run>>("/experiments?status=completed&size=100");
  return (
    <div className="stack">
      <Heading
        title="Reports and exports"
        subtitle="Download results, validated notebooks and reproducible dataset bundles."
      />
      <Card title="Experiment exports">
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Run</th>
                <th>JSON report</th>
                <th>Notebook</th>
                <th>Notebook and exact dataset</th>
              </tr>
            </thead>
            <tbody>
              {runs.data?.items.map((run) => (
                <tr key={run.id}>
                  <td>
                    <button className="text-button" onClick={() => context.openRun(run.id)}>
                      {run.name}
                    </button>
                  </td>
                  <td>
                    <LinkButton href={API + `/experiments/${run.id}/export`} download>
                      Results
                    </LinkButton>
                  </td>
                  <td>
                    <LinkButton href={API + `/experiments/${run.id}/export?format=ipynb`} download>
                      <FileCode2 size={15} /> IPYNB
                    </LinkButton>
                  </td>
                  <td>
                    <LinkButton href={API + `/experiments/${run.id}/export?format=zip`} download>
                      ZIP bundle
                    </LinkButton>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {!runs.data?.items.length && <Empty title="Complete a run to export it" />}
      </Card>
    </div>
  );
}
