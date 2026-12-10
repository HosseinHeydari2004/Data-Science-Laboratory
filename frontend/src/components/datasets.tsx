"use client";
import { useState } from "react";
import {
  Database,
  Download,
  FileUp,
  GitBranch,
  ListFilter,
  Plus,
  Redo2,
  Search,
  Undo2,
  UploadCloud,
} from "lucide-react";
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
  LinkButton,
  Metrics,
  Pager,
  Pending,
  pretty,
  request,
  Select,
  shortDate,
  uploadForm,
  uploadWithProgress,
  useApi,
  useDebounced,
} from "./common";
import { Chart, colors } from "./chart";
import type { Dataset, Operation, Page, Row, Scalar, Version } from "./types";
import type { Context } from "./workspace";

const fileTypes = ".csv,.tsv,.xlsx,.xls,.parquet";
type Eda = {
  numeric: string[];
  correlation: number[][];
  missing: Record<string, number>;
  points: Record<string, number[]>;
  duplicates: number;
};
type Stats = {
  name: string;
  dtype: string;
  missing: number;
  unique: number;
  sample?: number[];
  categories?: Record<string, number>;
  quantiles?: number[];
  [key: string]: unknown;
};

export function DatasetPick({
  context,
  version,
  chooseVersion,
}: {
  context: Context;
  version?: string;
  chooseVersion?: (value: string) => void;
}) {
  const versions = useApi<Version[]>(
    context.dataset ? `/datasets/${context.dataset.id}/versions` : null,
  );
  return (
    <div className="fields two">
      <Field title="Dataset">
        <Select
          value={context.dataset?.id ?? ""}
          onChange={context.setDataset}
          options={context.datasets.map((row) => [row.id, row.name])}
          placeholder="Select dataset"
        />
      </Field>
      {chooseVersion && (
        <Field title="Dataset version">
          <Select
            value={version || context.dataset?.current || ""}
            onChange={chooseVersion}
            options={(versions.data ?? []).map((row) => [
              row.id,
              `${row.id.slice(0, 8)} · ${row.id === context.dataset?.current ? "Current" : shortDate(row.created)}`,
            ])}
            placeholder="Select version"
          />
        </Field>
      )}
    </div>
  );
}

export function Datasets({ context, importOpen = false }: { context: Context; importOpen?: boolean }) {
  const [file, setFile] = useState<File>();
  const [sheet, setSheet] = useState("");
  const [sheets, setSheets] = useState<string[]>([]);
  const [progress, setProgress] = useState<number>();
  const [uploadOpen, setUploadOpen] = useState(importOpen);
  const [error, setError] = useState<unknown>();
  const [query, setQuery] = useState("");
  const [rename, setRename] = useState<string>();
  const [confirm, setConfirm] = useState(false);
  const [version, setVersion] = useState("");
  const [tab, setTab] = useState("table");
  const selected = context.dataset;
  const activeVersion = version || selected?.current;
  const info = useApi<Version>(activeVersion ? `/versions/${activeVersion}` : null);
  async function pick(value?: File) {
    if (!value) return;
    setError(undefined);
    setFile(value);
    setSheet("");
    setSheets([]);
    if (/\.xlsx?$/i.test(value.name)) {
      try {
        setSheets(await request<string[]>("/sheets", "POST", uploadForm(value)));
      } catch (reason) {
        setError(reason);
      }
    }
  }
  async function upload() {
    if (!file) return;
    setError(undefined);
    setProgress(0);
    try {
      const row = await uploadWithProgress<Dataset>(
        `/datasets${sheet ? "?sheet=" + encodeURIComponent(sheet) : ""}`,
        file,
        setProgress,
      );
      context.setDataset(row.id);
      setVersion("");
      setUploadOpen(false);
      setFile(undefined);
      context.notify(`Uploaded ${row.name}`);
    } catch (reason) {
      setError(reason);
    } finally {
      setProgress(undefined);
    }
  }
  return (
    <div className="stack">
      <Heading
        title="Dataset explorer"
        subtitle="Inspect schemas, distributions and individual records before training."
        actions={
          <>
            {selected && activeVersion && (
              <Button onClick={() => context.go("eda", `${selected.id}.${activeVersion}`)}>
                Open in EDA Studio
              </Button>
            )}
            <Button variant="primary" onClick={() => setUploadOpen(!uploadOpen)}>
              <UploadCloud size={16} /> Upload dataset
            </Button>
          </>
        }
      />
      <ErrorBox error={error} />
      {(uploadOpen || !selected) && (
        <Card title="Import a dataset" note="CSV, TSV, Excel or Parquet">
          <div className="card-body stack">
            <label
              className="dropzone"
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
                void pick(event.dataTransfer.files[0]);
              }}
            >
              <FileUp size={26} />
              <strong>{file?.name ?? "Drop a file or browse"}</strong>
              <input
                aria-label="Dataset file"
                type="file"
                accept={fileTypes}
                onChange={(event) => void pick(event.target.files?.[0])}
              />
            </label>
            {sheets.length > 0 && (
              <Field title="Workbook sheet">
                <Select
                  value={sheet}
                  onChange={setSheet}
                  options={sheets.map((name) => [name, name])}
                  placeholder={`Default · ${sheets[0]}`}
                />
              </Field>
            )}
            {progress !== undefined && (
              <progress max={100} value={progress} aria-label="Upload progress" />
            )}
            <div>
              <Button
                variant="primary"
                disabled={!file || progress !== undefined}
                onClick={() => void upload()}
              >
                Import file
              </Button>
            </div>
          </div>
        </Card>
      )}
      {selected && (
        <>
          <Card>
            <div className="card-body stack">
              <div className="toolbar">
                <div className="inline stretch">
                  <Database size={16} />
                  <Select
                    value={selected.id}
                    options={context.datasets
                      .filter(
                        (row) =>
                          row.id === selected.id || row.name.toLowerCase().includes(query.toLowerCase()),
                      )
                      .map((row) => [row.id, row.name])}
                    onChange={(value) => {
                      context.setDataset(value);
                      setVersion("");
                      setTab("table");
                    }}
                  />
                  <label className="search-field">
                    <Search size={15} />
                    <input
                      aria-label="Search datasets"
                      placeholder="Find a dataset"
                      value={query}
                      onChange={(event) => setQuery(event.target.value)}
                    />
                  </label>
                </div>
                <div className="actions">
                  <Button onClick={() => setRename(selected.name)}>Rename</Button>
                  <Button onClick={() => setConfirm(true)}>Delete</Button>
                  <LinkButton href={API + `/versions/${activeVersion}/export`} download>
                    <Download size={15} /> CSV
                  </LinkButton>
                  <LinkButton href={API + `/versions/${activeVersion}/export?format=parquet`} download>
                    Parquet
                  </LinkButton>
                </div>
              </div>
              {rename !== undefined && (
                <div className="inline">
                  <input
                    aria-label="Dataset name"
                    value={rename}
                    onChange={(event) => setRename(event.target.value)}
                  />
                  <Button
                    onClick={() =>
                      request(`/datasets/${selected.id}`, "PATCH", { name: rename })
                        .then(() => {
                          setRename(undefined);
                          context.notify("Dataset renamed");
                        })
                        .catch(setError)
                    }
                  >
                    Save name
                  </Button>
                </div>
              )}
              {confirm && (
                <div className="inline">
                  <span>Remove this dataset from the workspace?</span>
                  <Button
                    onClick={() =>
                      request(`/datasets/${selected.id}`, "DELETE")
                        .then(() => {
                          setConfirm(false);
                          setVersion("");
                          context.setDataset("");
                          context.notify("Dataset removed");
                        })
                        .catch(setError)
                    }
                  >
                    Remove dataset
                  </Button>
                  <Button onClick={() => setConfirm(false)}>Keep dataset</Button>
                </div>
              )}
              <Metrics
                values={{
                  rows: info.data?.rows ?? selected.rows,
                  columns: info.data?.columns.length ?? selected.columns.length,
                  missing_cells: info.data?.missing ?? selected.missing,
                  version: activeVersion?.slice(0, 8) ?? null,
                }}
              />
            </div>
          </Card>
          <div className="tabs">
            {[
              ["table", "Data preview"],
              ["eda", "Exploratory analysis"],
              ["versions", "Version history"],
            ].map(([key, title]) => (
              <Button key={key} className={tab === key ? "active" : ""} onClick={() => setTab(key)}>
                {title}
              </Button>
            ))}
          </div>
          {activeVersion &&
            info.data &&
            (tab === "versions" ? (
              <Versions
                context={context}
                dataset={selected}
                active={activeVersion}
                setVersion={setVersion}
              />
            ) : (
              <Explorer key={activeVersion} version={info.data} mode={tab} theme={context.theme} />
            ))}
          {info.isPending && <Pending />}
        </>
      )}
    </div>
  );
}

function Explorer({ version, mode, theme }: { version: Version; mode: string; theme: string }) {
  const [page, setPage] = useState(0);
  const [requestedSize, setRequestedSize] = useState(20);
  const limits = useApi<{ preview_rows: number }>("/health");
  const maxSize = limits.data?.preview_rows ?? 100;
  const size = Math.min(requestedSize, maxSize);
  const [sort, setSort] = useState<[string, boolean]>();
  const [column, setColumn] = useState(version.columns[0].name);
  const [hidden, setHidden] = useState<string[]>([]);
  const [filter, setFilter] = useState("");
  const [chart, setChart] = useState("histogram");
  const [axisY, setAxisY] = useState("");
  const search = useDebounced(filter);
  const params = new URLSearchParams({
    page: String(page),
    size: String(size),
    filter_column: column,
    q: search,
  });
  if (sort) {
    params.set("sort", sort[0]);
    params.set("descending", String(sort[1]));
  }
  const rows = useApi<Page<Row>>(mode === "table" ? `/versions/${version.id}/rows?${params}` : null);
  const stats = useApi<Stats>(`/versions/${version.id}/eda?column=${encodeURIComponent(column)}`);
  const summary = useApi<Eda>(mode === "eda" ? `/versions/${version.id}/eda` : null);
  const points = summary.data?.points;
  const x = summary.data?.numeric.includes(column) ? column : summary.data?.numeric[0];
  const y = axisY || summary.data?.numeric[1] || x;
  return (
    <div className="context-grid">
      <div className="stack">
        {mode === "table" ? (
          <Card
            title="Records"
            action={
              <div className="inline">
                <label className="search-field">
                  <ListFilter size={15} />
                  <input
                    aria-label="Filter selected column"
                    placeholder={`Filter ${column}`}
                    value={filter}
                    onChange={(event) => {
                      setFilter(event.target.value);
                      setPage(0);
                    }}
                  />
                </label>
                <details className="pop">
                  <summary className="button">Columns</summary>
                  <div>
                    {version.columns.map((item) => (
                      <label key={item.name} className="check">
                        <input
                          type="checkbox"
                          checked={!hidden.includes(item.name)}
                          onChange={() =>
                            setHidden(
                              hidden.includes(item.name)
                                ? hidden.filter((name) => name !== item.name)
                                : [...hidden, item.name],
                            )
                          }
                        />
                        {item.name}
                      </label>
                    ))}
                  </div>
                </details>
              </div>
            }
          >
            <ErrorBox error={rows.error} />
            {rows.data ? (
              <>
                <DataTable
                  rows={rows.data.items}
                  columns={[
                    "__sample_id",
                    ...version.columns.map((item) => item.name).filter((name) => !hidden.includes(name)),
                  ]}
                  selected={column}
                  sort={sort}
                  onSelect={(name) => {
                    if (name !== "__sample_id") {
                      setColumn(name);
                      setPage(0);
                    }
                  }}
                  onSort={(name) => {
                    setSort([name, sort?.[0] === name ? !sort[1] : false]);
                    setPage(0);
                  }}
                />
                <div className="preview-page-size">
                  <label>
                    Rows per page{" "}
                    <select
                      value={size}
                      onChange={(event) => {
                        setRequestedSize(Number(event.target.value));
                        setPage(0);
                      }}
                    >
                      {[...new Set([20, 50, 100, maxSize].filter((option) => option <= maxSize))]
                        .sort((a, b) => a - b)
                        .map((option) => (
                          <option value={option} key={option}>
                            {option}
                          </option>
                        ))}
                    </select>
                  </label>
                </div>
                <Pager page={page} total={rows.data.total} size={size} setPage={setPage} />
              </>
            ) : (
              <Pending />
            )}
          </Card>
        ) : (
          <>
            <ErrorBox error={summary.error} />
            {summary.data && (
              <div className="fields two">
                <Card title="Correlation matrix" note="Pearson correlation across numeric columns">
                  <Chart
                    theme={theme}
                    data={[
                      {
                        type: "heatmap",
                        z: summary.data.correlation,
                        x: summary.data.numeric,
                        y: summary.data.numeric,
                        colorscale: [
                          [0, "#2a9fa8"],
                          [0.5, "#232236"],
                          [1, "#a78bfa"],
                        ],
                        zmin: -1,
                        zmax: 1,
                      },
                    ]}
                  />
                </Card>
                <Card title="Missing values" note={`${summary.data.duplicates} duplicate rows`}>
                  <Chart
                    theme={theme}
                    data={[
                      {
                        type: "bar",
                        x: Object.keys(summary.data.missing),
                        y: Object.values(summary.data.missing),
                      },
                    ]}
                  />
                </Card>
              </div>
            )}
            {points && x && y && (
              <Card
                title="Feature relationships"
                action={
                  <Select
                    value={y}
                    onChange={setAxisY}
                    options={Object.keys(points).map((name) => [name, name])}
                  />
                }
              >
                <Chart
                  theme={theme}
                  data={[
                    {
                      type: "scatter",
                      mode: "markers",
                      x: points[x],
                      y: points[y],
                      marker: { size: 6, opacity: 0.65 },
                    },
                  ]}
                  layout={{ xaxis: { title: { text: x } }, yaxis: { title: { text: y } } }}
                />
              </Card>
            )}
          </>
        )}
      </div>
      <Card title="Column profile" note="Select a column to inspect its distribution.">
        <div className="card-body stack">
          <Select
            value={column}
            onChange={(name) => {
              setColumn(name);
              setPage(0);
            }}
            options={version.columns.map((item) => [item.name, item.name])}
          />
          <ErrorBox error={stats.error} />
          {stats.data && (
            <>
              <Badge>{stats.data.dtype}</Badge>
              <Metrics
                values={Object.fromEntries(
                  ["missing", "unique", "mean", "median", "std", "min", "max", "potential_outliers"]
                    .filter((key) => key in stats.data!)
                    .map((key) => [key, stats.data![key] as Scalar]),
                )}
              />
              {stats.data.sample && (
                <>
                  <Select value={chart} onChange={setChart} options={["histogram", "box", "violin"]} />
                  <Chart
                    height={178}
                    theme={theme}
                    data={[
                      {
                        type: chart,
                        [chart === "histogram" ? "x" : "y"]: stats.data.sample,
                        marker: { color: colors[0] },
                        points: false,
                      },
                    ]}
                  />
                  <small className="muted">
                    Quartiles · {stats.data.quantiles?.map(display).join(" / ")}
                  </small>
                </>
              )}
              {stats.data.categories && (
                <Chart
                  height={200}
                  theme={theme}
                  data={[
                    {
                      type: "bar",
                      x: Object.keys(stats.data.categories),
                      y: Object.values(stats.data.categories),
                    },
                  ]}
                />
              )}
            </>
          )}
        </div>
      </Card>
    </div>
  );
}

function Versions({
  context,
  dataset,
  active,
  setVersion,
}: {
  context: Context;
  dataset: Dataset;
  active: string;
  setVersion: (value: string) => void;
}) {
  const all = useApi<Version[]>(`/datasets/${dataset.id}/versions`);
  const current = all.data?.find((row) => row.id === active);
  const rows = useApi<Page<Row>>(active ? `/versions/${active}/rows?size=6` : null);
  const [error, setError] = useState<unknown>();
  async function restore(path: string) {
    try {
      const value = await request<Dataset>(path, "POST");
      setVersion(value.current);
      context.notify("Active dataset version updated");
    } catch (reason) {
      setError(reason);
    }
  }
  const pointer = all.data?.find((row) => row.id === dataset.current);
  return (
    <div className="stack">
      <ErrorBox error={error} />
      <Card
        title="Version lineage"
        action={
          <div className="actions">
            <Button
              disabled={!pointer?.parent}
              onClick={() => void restore(`/datasets/${dataset.id}/navigate/undo`)}
            >
              <Undo2 size={15} /> Undo
            </Button>
            <Button
              disabled={!all.data?.some((row) => row.parent === dataset.current)}
              onClick={() => void restore(`/datasets/${dataset.id}/navigate/redo`)}
            >
              <Redo2 size={15} /> Redo
            </Button>
          </div>
        }
      >
        <div className="card-body timeline">
          {all.data?.map((row) => (
            <div key={row.id} className="timeline-row">
              <GitBranch size={16} />
              <button className="text-button mono" onClick={() => setVersion(row.id)}>
                {row.id.slice(0, 8)}
              </button>
              <span className="muted">{row.parent ? `from ${row.parent.slice(0, 8)}` : "Imported"}</span>
              <span>{row.rows} rows</span>
              <span className="muted">{shortDate(row.created)}</span>
              {row.id === dataset.current ? (
                <Badge status="completed">Current</Badge>
              ) : (
                <Button onClick={() => void restore(`/datasets/${dataset.id}/restore/${row.id}`)}>
                  Restore
                </Button>
              )}
            </div>
          ))}
        </div>
      </Card>
      {current && (
        <Card title={`Version ${current.id.slice(0, 8)}`} note={current.fingerprint}>
          <div className="card-body stack">
            <Metrics
              values={{
                rows: current.rows,
                columns: current.columns.length,
                missing: current.missing,
                row_change: current.before ? current.rows - current.before.rows : null,
                missing_change: current.before ? current.missing - current.before.missing : null,
              }}
            />
            {current.operations.length > 0 && (
              <pre className="log">{JSON.stringify(current.operations, null, 2)}</pre>
            )}
            {rows.data && (
              <DataTable rows={rows.data.items} columns={current.columns.map((row) => row.name)} />
            )}
          </div>
        </Card>
      )}
    </div>
  );
}

const operations = [
  "deduplicate",
  "drop_missing",
  "drop_column",
  "rename_column",
  "remove_rows",
  "convert",
  "replace",
  "filter",
  "clip",
  "remove_outside",
  "log",
  "date_parts",
  "sum",
];
function valueOf(value: string) {
  try {
    return JSON.parse(value) as unknown;
  } catch {
    return value;
  }
}
type Preview = Version & { sample: Row[] };
export function Prepare({ context, initialRows }: { context: Context; initialRows?: number[] }) {
  const [plan, setPlan] = useState<Operation[]>(
    initialRows?.length ? [{ kind: "remove_rows", value: initialRows }] : [],
  );
  const [preview, setPreview] = useState<Preview>();
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const [kind, setKind] = useState("deduplicate");
  const [column, setColumn] = useState("");
  const [value, setValue] = useState("");
  const [match, setMatch] = useState("");
  const [operator, setOperator] = useState("eq");
  const selected = context.dataset;
  function add() {
    setPlan([
      ...plan,
      {
        kind,
        ...(column && !["deduplicate", "remove_rows"].includes(kind) ? { column } : {}),
        value: valueOf(value),
        match: valueOf(match),
        operator,
      },
    ]);
    setPreview(undefined);
  }
  async function apply(commit: boolean) {
    if (!selected) return;
    setBusy(true);
    setError(undefined);
    try {
      const result = await request<Preview>(
        `/versions/${selected.current}/prepare?preview=${!commit}`,
        "POST",
        { operations: plan },
      );
      if (commit) {
        setPlan([]);
        setPreview(undefined);
        context.notify(`Saved a new version · ${result.id.slice(0, 8)}`);
      } else setPreview(result);
    } catch (reason) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="stack">
      <Heading
        title="Data preparation"
        subtitle="Preview deterministic edits and commit an immutable dataset version."
      />
      <ErrorBox error={error} />
      <Card title="Source data">
        <div className="card-body">
          <DatasetPick
            context={{
              ...context,
              setDataset: (id) => {
                context.setDataset(id);
                setPlan([]);
                setPreview(undefined);
                setColumn("");
              },
            }}
          />
        </div>
      </Card>
      {!selected ? (
        <Empty title="Import a dataset to begin" />
      ) : (
        <div className="context-grid">
          <div className="stack">
            <Card
              title="Recipe builder"
              note="Edits can remove or change rows in the new version. Earlier versions remain available."
            >
              <div className="card-body stack">
                <div className="fields two">
                  <Field title="Operation">
                    <Select
                      value={kind}
                      onChange={(next) => {
                        setKind(next);
                        setColumn("");
                        setValue("");
                        setMatch("");
                      }}
                      options={operations}
                    />
                  </Field>
                  {!["deduplicate", "remove_rows"].includes(kind) && (
                    <Field title="Column">
                      <Select
                        value={column}
                        onChange={setColumn}
                        options={selected.columns.map((item) => [item.name, item.name])}
                        placeholder="Select a column"
                      />
                    </Field>
                  )}
                  {!["deduplicate", "drop_missing", "drop_column"].includes(kind) &&
                    (kind === "convert" ? (
                      <Field title="Data type">
                        <Select
                          value={value}
                          onChange={setValue}
                          options={["string", "Float64", "Int64", "boolean", "datetime"].map((key) => [
                            key,
                            key,
                          ])}
                          placeholder="Select type"
                        />
                      </Field>
                    ) : (
                      <Field
                        title="Value"
                        help={
                          ["clip", "remove_outside"].includes(kind)
                            ? "Enter bounds as [lower, upper]."
                            : kind === "remove_rows"
                              ? "Enter sample IDs as a JSON list."
                              : "Use JSON for numbers, booleans or lists."
                        }
                      >
                        <input value={value} onChange={(event) => setValue(event.target.value)} />
                      </Field>
                    ))}
                  {["replace", "sum"].includes(kind) && (
                    <Field title={kind === "replace" ? "Match value" : "Second column"}>
                      <input value={match} onChange={(event) => setMatch(event.target.value)} />
                    </Field>
                  )}
                  {kind === "filter" && (
                    <Field title="Operator">
                      <Select
                        value={operator}
                        onChange={setOperator}
                        options={["eq", "ne", "gt", "ge", "lt", "le"]}
                      />
                    </Field>
                  )}
                </div>
                <div className="actions">
                  <Button onClick={add}>
                    <Plus size={15} /> Add operation
                  </Button>
                  <Button disabled={!plan.length || busy} onClick={() => void apply(false)}>
                    Preview changes
                  </Button>
                  <Button variant="primary" disabled={!preview || busy} onClick={() => void apply(true)}>
                    Commit version
                  </Button>
                </div>
              </div>
            </Card>
            {preview && (
              <Card title="Preview">
                <div className="card-body stack">
                  <Metrics
                    values={{
                      rows_before: preview.before?.rows ?? null,
                      rows_after: preview.rows,
                      missing_before: preview.before?.missing ?? null,
                      missing_after: preview.missing,
                    }}
                  />
                  <DataTable rows={preview.sample} columns={preview.columns.map((item) => item.name)} />
                </div>
              </Card>
            )}
          </div>
          <Card title="Operation sequence">
            <div className="card-body stack">
              {plan.map((op, i) => (
                <div className="sequence" key={i}>
                  <span>
                    <strong>{pretty(op.kind)}</strong>
                    <small>
                      {op.column ?? "All rows"} {op.value ? display(op.value) : ""}
                    </small>
                  </span>
                  <Button
                    variant="quiet"
                    onClick={() => {
                      setPlan(plan.filter((_, key) => key !== i));
                      setPreview(undefined);
                    }}
                  >
                    Remove
                  </Button>
                </div>
              ))}
              {!plan.length && <Empty title="Recipe is empty" />}
              <p className="muted">Configure learned scaling, imputation and encoding in Train.</p>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
