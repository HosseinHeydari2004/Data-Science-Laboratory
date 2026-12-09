"use client";
import { useState } from "react";
import { ArrowLeft, ArrowRight, Play } from "lucide-react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import {
  Button,
  Card,
  DataTable,
  Empty,
  ErrorBox,
  Field,
  Heading,
  pretty,
  request,
  Select,
  useApi,
} from "./common";
import { DatasetPick } from "./datasets";
import type { Catalog, Config, Page, Parameter, Row, Run, Scalar, Version } from "./types";
import type { Context } from "./workspace";

export const tasks: [string, string][] = [
  ["binary", "Binary classification"],
  ["multiclass", "Multiclass classification"],
  ["regression", "Regression"],
  ["clustering", "Clustering"],
];
const policy = ["holdout", "stratified", "kfold", "stratified_kfold", "group", "time"];
const review = z.object({ name: z.string().trim().min(1, "Enter an experiment name").max(120) });
const steps = ["Dataset", "Task", "Features", "Validation", "Algorithm", "Parameters", "Review"];
const fallback: Config = {
  name: "",
  version: "",
  task: "binary",
  target: null,
  features: [],
  categorical: [],
  algorithm: "",
  params: {},
  preprocessing: {},
  validation: "stratified_kfold",
  test_size: 0.25,
  folds: 5,
  seed: 42,
  group: null,
  time: null,
  reduction: "pca",
  dimensions: 2,
};

export function ParameterControl({
  title,
  definition,
  value,
  onChange,
}: {
  title: string;
  definition: Parameter;
  value: Scalar;
  onChange: (v: Scalar) => void;
}) {
  return (
    <Field title={pretty(title)} help={definition.description}>
      {definition.type === "choice" ? (
        <Select
          value={String(value ?? "")}
          onChange={onChange}
          options={(definition.choices ?? []).map((key) => [key, key])}
        />
      ) : (
        <input
          type="number"
          step={definition.type === "integer" ? 1 : "any"}
          min={definition.min}
          max={definition.max}
          value={value === null ? "" : Number(value)}
          placeholder="Automatic"
          onChange={(event) => onChange(event.target.value === "" ? null : Number(event.target.value))}
        />
      )}
    </Field>
  );
}

export function Train({
  context,
  cluster = false,
  initial,
}: {
  context: Context;
  cluster?: boolean;
  initial?: Config;
}) {
  const [step, setStep] = useState(cluster ? 2 : 0);
  const [config, setConfig] = useState<Config>(
    initial ?? {
      ...fallback,
      ...(cluster
        ? { task: "clustering", name: "Clustering run", algorithm: "K-Means", validation: "holdout" }
        : {}),
    },
  );
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const form = useForm<z.infer<typeof review>>({
    resolver: zodResolver(review),
    defaultValues: { name: config.name },
  });
  const version = config.version || context.dataset?.current || "";
  const info = useApi<Version>(version ? `/versions/${version}` : null);
  const preview = useApi<Page<Row>>(
    version && !cluster && step === 0 ? `/versions/${version}/rows?size=5` : null,
  );
  const catalog = useApi<Catalog>(`/algorithms?task=${config.task}`);
  const algorithm = config.algorithm || catalog.data?.algorithms[0] || "";
  const definitions = useApi<Record<string, Parameter>>(
    algorithm ? `/parameters?task=${config.task}&algorithm=${encodeURIComponent(algorithm)}` : null,
  );
  const templates = useApi<{ id: string; name: string; config: Config }[]>(
    cluster ? null : "/templates",
  );
  const columns = info.data?.columns ?? [];
  const taskIsCluster = config.task === "clustering";
  const candidateFeatures = columns.filter(
    (col) => ![config.target, config.group, config.time].includes(col.name),
  );
  const usable = candidateFeatures.map((col) => col.name);
  const selected = config.features.length
    ? config.features.filter((col) => usable.includes(col))
    : usable;
  const validation = config.validation;
  const target = columns.find((col) => col.name === config.target);
  const suggestion = target
    ? target.unique === 2
      ? "Binary classification"
      : target.unique < 15
        ? "Multiclass classification"
        : /int|float/.test(target.dtype)
          ? "Regression"
          : "Choose the task for your target"
    : undefined;
  function patch(data: Partial<Config>) {
    setConfig((current) => ({ ...current, ...data }));
  }
  function applyTemplate(id: string) {
    const template = templates.data?.find((row) => row.id === id);
    if (template) {
      setConfig(template.config);
      form.reset({ name: template.name });
    }
  }
  async function save(template: boolean, name: string) {
    setError(undefined);
    setBusy(true);
    try {
      const result = await request<Run>(template ? "/templates" : "/experiments", "POST", {
        ...config,
        name,
        version,
        algorithm,
        features: selected,
        categorical: config.categorical.filter((col) => selected.includes(col)),
        target: taskIsCluster ? null : config.target,
      });
      context.notify(template ? "Template saved" : "Experiment queued");
      if (!template) context.openRun(result.id);
    } catch (reason) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  }
  function toggleFeature(name: string, enable: boolean) {
    const result = enable ? [...selected, name] : selected.filter((key) => key !== name);
    if (result.length) patch({ features: result });
  }
  const featurePanel = (
    <div className="stack">
      {!taskIsCluster && (
        <Field title="Target column" help={suggestion ? `Suggested task · ${suggestion}` : undefined}>
          <Select
            value={config.target ?? ""}
            options={columns.map((col) => [col.name, col.name])}
            placeholder="Select target"
            onChange={(name) => patch({ target: name || null })}
          />
        </Field>
      )}
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Include</th>
              <th>Feature</th>
              <th>Detected type</th>
              <th>Treat as category</th>
            </tr>
          </thead>
          <tbody>
            {candidateFeatures.map((col) => (
              <tr key={col.name}>
                <td>
                  <input
                    aria-label={`Include ${col.name}`}
                    type="checkbox"
                    checked={selected.includes(col.name)}
                    onChange={(event) => toggleFeature(col.name, event.target.checked)}
                  />
                </td>
                <td>{col.name}</td>
                <td className="muted">{col.dtype}</td>
                <td>
                  <input
                    aria-label={`Categorical ${col.name}`}
                    type="checkbox"
                    checked={config.categorical.includes(col.name)}
                    onChange={(event) =>
                      patch({
                        categorical: event.target.checked
                          ? [...config.categorical, col.name]
                          : config.categorical.filter((key) => key !== col.name),
                      })
                    }
                  />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="fields two">
        {Object.entries(catalog.data?.preprocessing ?? {}).map(([key, choices]) => (
          <Field key={key} title={pretty(key)}>
            <Select
              value={config.preprocessing[key] ?? catalog.data?.defaults[key] ?? ""}
              onChange={(value) => patch({ preprocessing: { ...config.preprocessing, [key]: value } })}
              options={choices.filter(
                (choice) =>
                  choice !== "target" || (!taskIsCluster && !["group", "time"].includes(validation)),
              )}
            />
          </Field>
        ))}
      </div>
    </div>
  );
  const parameterPanel = (
    <div className="stack">
      <div className="actions">
        <Button onClick={() => patch({ params: {} })}>Reset defaults</Button>
      </div>
      <div className="fields two">
        {Object.entries(definitions.data ?? {}).map(([key, definition]) => (
          <ParameterControl
            key={key}
            title={key}
            definition={definition}
            value={key in config.params ? config.params[key] : definition.default}
            onChange={(value) => patch({ params: { ...config.params, [key]: value } })}
          />
        ))}
      </div>
      {definitions.data && !Object.keys(definitions.data).length && (
        <Empty title="This estimator uses its default settings" />
      )}
      <ErrorBox error={definitions.error} />
    </div>
  );
  const modelPicker = (
    <Field title="Estimator">
      <Select
        value={algorithm}
        options={(catalog.data?.algorithms ?? []).map((name) => [name, name])}
        onChange={(value) => patch({ algorithm: value, params: {} })}
      />
    </Field>
  );
  const runForm = (
    <div className="stack">
      <Field title="Experiment name">
        <input placeholder="e.g. Logistic baseline" {...form.register("name")} />
      </Field>
      <ErrorBox error={form.formState.errors.name?.message} />
      <div className="actions">
        <Button
          variant="primary"
          disabled={busy || !version || !selected.length || (!taskIsCluster && !config.target)}
          onClick={form.handleSubmit((values) => save(false, values.name))}
        >
          <Play size={16} /> Run experiment
        </Button>
        <Button
          disabled={busy || !version}
          onClick={form.handleSubmit((values) => save(true, values.name))}
        >
          Save as template
        </Button>
      </div>
    </div>
  );
  return (
    <div className="stack">
      <Heading
        title={cluster ? "Clustering workspace" : "Training workspace"}
        subtitle={
          cluster
            ? "Discover groups and inspect low-dimensional embeddings."
            : "Configure reproducible training with fold-local preprocessing."
        }
      />
      <ErrorBox error={error} />
      {!cluster && (
        <div className="wizard">
          {steps.map((label, index) => (
            <Button
              key={label}
              className={index === step ? "active" : ""}
              onClick={() => setStep(index)}
            >
              <span>{index + 1}</span>
              {label}
            </Button>
          ))}
        </div>
      )}
      <div className="context-grid">
        <div className="stack">
          {(cluster || step === 0) && (
            <Card title="Select data" note="Experiments are pinned to an immutable dataset version.">
              <div className="card-body stack">
                <DatasetPick
                  context={{
                    ...context,
                    setDataset: (id) => {
                      context.setDataset(id);
                      patch({
                        version: "",
                        target: null,
                        features: [],
                        categorical: [],
                        group: null,
                        time: null,
                      });
                    },
                  }}
                  version={version}
                  chooseVersion={(value) =>
                    patch({ version: value, target: null, features: [], categorical: [] })
                  }
                />
                {preview.data && (
                  <DataTable rows={preview.data.items} columns={columns.map((col) => col.name)} />
                )}
                {templates.data && templates.data.length > 0 && (
                  <Field title="Load template">
                    <Select
                      value=""
                      onChange={applyTemplate}
                      options={templates.data.map((row) => [row.id, row.name])}
                      placeholder="Choose a saved configuration"
                    />
                  </Field>
                )}
              </div>
            </Card>
          )}
          {!cluster && step === 1 && (
            <Card title="Choose a task">
              <div className="card-body choices">
                {tasks.map(([key, label]) => (
                  <Button
                    key={key}
                    className={config.task === key ? "active" : ""}
                    onClick={() =>
                      patch({
                        task: key,
                        algorithm: "",
                        params: {},
                        target: null,
                        validation: ["regression", "clustering"].includes(key)
                          ? "kfold"
                          : "stratified_kfold",
                        preprocessing: {},
                      })
                    }
                  >
                    {label}
                  </Button>
                ))}
              </div>
            </Card>
          )}
          {(cluster || step === 2) && (
            <Card title="Features and preprocessing">
              <div className="card-body">
                {columns.length ? featurePanel : <Empty title="Select a dataset first" />}
              </div>
            </Card>
          )}
          {!cluster && step === 3 && (
            <Card title="Evaluation protocol">
              <div className="card-body fields two">
                <Field title="Validation strategy">
                  <Select
                    value={validation}
                    options={policy.filter(
                      (key) => config.task !== "regression" || !key.startsWith("stratified"),
                    )}
                    onChange={(value) =>
                      patch({
                        validation: value,
                        group: null,
                        time: null,
                        preprocessing:
                          config.preprocessing.encoder === "target" && ["group", "time"].includes(value)
                            ? { ...config.preprocessing, encoder: "onehot" }
                            : config.preprocessing,
                      })
                    }
                  />
                </Field>
                <Field title="Random seed">
                  <input
                    type="number"
                    min={0}
                    value={config.seed}
                    onChange={(event) => patch({ seed: Number(event.target.value) })}
                  />
                </Field>
                {["holdout", "stratified"].includes(validation) ? (
                  <Field title="Holdout fraction">
                    <input
                      type="number"
                      min=".1"
                      max=".5"
                      step=".05"
                      value={config.test_size}
                      onChange={(event) => patch({ test_size: Number(event.target.value) })}
                    />
                  </Field>
                ) : (
                  <Field title="Number of folds">
                    <input
                      type="number"
                      min={2}
                      max={10}
                      value={config.folds}
                      onChange={(event) => patch({ folds: Number(event.target.value) })}
                    />
                  </Field>
                )}
                {["group", "time"].includes(validation) && (
                  <Field title={validation === "group" ? "Group column" : "Time column"}>
                    <Select
                      value={(validation === "group" ? config.group : config.time) ?? ""}
                      options={columns
                        .filter((col) => col.name !== config.target)
                        .map((col) => [col.name, col.name])}
                      onChange={(name) =>
                        patch(validation === "group" ? { group: name } : { time: name })
                      }
                      placeholder="Select column"
                    />
                  </Field>
                )}
              </div>
            </Card>
          )}
          {(cluster || step === 4) && (
            <Card title="Model selection">
              <div className="card-body stack">
                {modelPicker}
                {taskIsCluster && (
                  <div className="fields two">
                    <Field title="Embedding method">
                      <Select
                        value={config.reduction}
                        onChange={(value) => patch({ reduction: value })}
                        options={[
                          ["pca", "PCA"],
                          ["tsne", "t-SNE"],
                          ["umap", "UMAP"],
                        ]}
                      />
                    </Field>
                    <Field title="Dimensions">
                      <Select
                        value={String(config.dimensions)}
                        onChange={(value) => patch({ dimensions: Number(value) })}
                        options={[
                          ["2", "2D"],
                          ["3", "3D"],
                        ]}
                      />
                    </Field>
                  </div>
                )}
              </div>
            </Card>
          )}
          {(cluster || step === 5) && (
            <Card title="Hyperparameters">
              <div className="card-body">{parameterPanel}</div>
            </Card>
          )}
          {(cluster || step === 6) && (
            <Card title="Review and run">
              <div className="card-body">{runForm}</div>
            </Card>
          )}
          {!cluster && (
            <div className="toolbar">
              <Button disabled={step === 0} onClick={() => setStep(step - 1)}>
                <ArrowLeft size={15} /> Back
              </Button>
              <Button disabled={step === 6} onClick={() => setStep(step + 1)}>
                Continue <ArrowRight size={15} />
              </Button>
            </div>
          )}
        </div>
        <Card title="Configuration">
          <div className="card-body stack detail-list">
            <dl>
              <dt>Dataset</dt>
              <dd>{context.dataset?.name ?? "—"}</dd>
              <dt>Version</dt>
              <dd className="mono">{version.slice(0, 8) || "—"}</dd>
              <dt>Task</dt>
              <dd>{tasks.find(([key]) => key === config.task)?.[1]}</dd>
              <dt>Target</dt>
              <dd>{config.target ?? "—"}</dd>
              <dt>Features</dt>
              <dd>{selected.length}</dd>
              <dt>Estimator</dt>
              <dd>{algorithm || "—"}</dd>
              <dt>Validation</dt>
              <dd>{taskIsCluster ? "In-sample diagnostics" : pretty(validation)}</dd>
              <dt>Seed</dt>
              <dd>{config.seed}</dd>
            </dl>
            {step === 6 && (
              <pre className="log">
                {JSON.stringify({ ...config, version, algorithm, features: selected }, null, 2)}
              </pre>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}
