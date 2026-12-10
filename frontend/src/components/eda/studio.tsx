"use client";

import { useCallback, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowDown,
  ArrowRight,
  ArrowUp,
  BarChart3,
  ChartNoAxesCombined,
  Copy,
  Database,
  Download,
  FlaskConical,
  Maximize2,
  Plus,
  Save,
  Search,
  Trash2,
} from "lucide-react";
import { Chart, type ChartTools } from "../chart";
import {
  API,
  Badge,
  Button,
  Card,
  DataTable,
  Empty,
  ErrorBox,
  Field,
  Heading,
  Metrics,
  Pending,
  Select,
  display,
  pretty,
  request,
  useApi,
  useDebounced,
} from "../common";
import type { Context } from "../workspace";
import type { Job, JobResult, Page, Row, Run, Version } from "../types";
import { ColumnCard, Configuration, Filters } from "./controls";
import {
  eligible,
  initialSpec,
  withScope,
  type Board,
  type Figure,
  type Filter,
  type Item,
  type Profile,
  type Rows,
  type Slot,
  type Spec,
  type Suggestion,
} from "./types";
import "./studio.css";

const sections = [
  "Overview",
  "Univariate",
  "Bivariate",
  "Multivariate",
  "Correlation",
  "Missing Values",
  "Outliers",
  "Statistics",
  "Target",
  "Time Series",
  "Price & Finance",
  "Model Analysis",
  "Chart Builder",
  "Saved Dashboards",
  "EDA Report",
];
const currencies = { rows: "Rows", columns: "Columns", memory_mib: "Memory MiB" };
const important = new Set(["rows", "columns", "missing_cells", "duplicate_rows", "numeric", "time"]);
const none: Filter[] = [];

async function download(path: string, payload: unknown, filename: string) {
  const response = await fetch(API + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => undefined);
    throw new Error(
      typeof body?.detail === "string" ? body.detail : "Export failed. Check the selection.",
    );
  }
  const url = URL.createObjectURL(await response.blob());
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}

function ChartView({
  version,
  spec,
  theme,
  height = 380,
  onInspect,
  computed,
  modelExport,
}: {
  version: string;
  spec: Spec;
  theme: string;
  height?: number;
  onInspect: (ids: number[]) => void;
  computed?: Figure;
  modelExport?: object;
}) {
  const chart = useQuery({
    queryKey: ["eda-figure", version, spec],
    enabled: !computed,
    staleTime: 300_000,
    retry: false,
    queryFn: ({ signal }) => request<Figure>(`/eda/versions/${version}/figure`, "POST", spec, signal),
  });
  const result = computed ?? chart.data;
  const tools = useRef<ChartTools>(null);
  const region = useRef<HTMLElement>(null);
  const [error, setError] = useState<unknown>();
  const layout = useMemo(
    () => ({ uirevision: JSON.stringify(spec), ...result?.layout }),
    [result, spec],
  );
  async function image(format: "png" | "svg") {
    try {
      if (!tools.current) throw new Error("Wait for the chart to finish rendering.");
      await tools.current.download(format);
    } catch (reason) {
      setError(reason);
    }
  }
  return (
    <section ref={region} className="eda-figure">
      {chart.error && !computed ? (
        <div className="eda-figure-message">
          <ErrorBox error={chart.error} />
        </div>
      ) : null}
      {!result && !chart.error && (
        <div className="eda-figure-message">
          <Pending />
        </div>
      )}
      {result && (
        <>
          <div className="eda-figure-head">
            <div>
              <h2>{result.title}</h2>
              <p>
                {display(result.filtered_rows)} filtered rows · {display(result.chart_records)} chart
                records
              </p>
            </div>
            <div className="actions">
              <details className="eda-export-menu">
                <summary className="button">
                  <Download size={14} /> Export
                </summary>
                <div>
                  <Button onClick={() => void image("png")}>PNG</Button>
                  <Button onClick={() => void image("svg")}>SVG</Button>
                  <Button
                    onClick={() =>
                      download(
                        modelExport ? "/eda/model-chart.csv" : `/eda/versions/${version}/chart.csv`,
                        modelExport ?? spec,
                        "eda-chart.csv",
                      ).catch(setError)
                    }
                  >
                    Chart CSV
                  </Button>
                  {!modelExport && (
                    <Button
                      onClick={() =>
                        download(
                          `/eda/versions/${version}/chart.csv?source=true`,
                          spec,
                          "eda-source.csv",
                        ).catch(setError)
                      }
                    >
                      Source CSV
                    </Button>
                  )}
                </div>
              </details>
              <Button
                aria-label="Fullscreen chart"
                title="Fullscreen chart"
                onClick={() => {
                  if (document.fullscreenElement) void document.exitFullscreen();
                  else void region.current?.requestFullscreen().catch(setError);
                }}
              >
                <Maximize2 size={14} />
              </Button>
            </div>
          </div>
          {result.sample && (
            <div className="eda-chart-note">
              <Badge>
                {display(result.sample.shown)} of {display(result.sample.total)}
              </Badge>{" "}
              {result.sample.method}
            </div>
          )}
          <ErrorBox error={error} />
          <Chart
            data={result.data}
            theme={theme}
            layout={layout}
            height={height}
            tools={tools}
            onPick={onInspect}
          />
          {result.notes.length > 0 && (
            <ul className="eda-chart-notes">
              {result.notes.map((note, i) => (
                <li key={i}>{note}</li>
              ))}
            </ul>
          )}
        </>
      )}
    </section>
  );
}

function Overview({
  data,
  catalog,
  pick,
}: {
  data: Profile;
  catalog: Item[];
  pick: (item: Item, suggestion?: Suggestion) => void;
}) {
  const [column, setColumn] = useState("");
  const selected = data.columns.find((item) => item.name === column) ?? data.columns[0];
  const values: Record<string, number> = {
    rows: data.rows,
    columns: data.column_count,
    missing_cells: data.missing,
    duplicate_rows: data.duplicates,
    numeric: data.types.num ?? 0,
    time: data.types.time ?? 0,
    memory_mib: data.memory_bytes / 1048576,
    categorical: data.types.cat ?? 0,
    boolean: data.types.bool ?? 0,
    constant: data.constants,
    high_cardinality: data.high_cardinality,
    possible_identifiers: data.identifiers,
    infinity: data.infinite,
    iqr_flags: data.outliers,
  };
  return (
    <div className="stack">
      <div className="eda-metric-strip">
        {Object.entries(values)
          .filter(([key]) => important.has(key))
          .map(([key, value]) => (
            <div key={key}>
              <span>{currencies[key as keyof typeof currencies] ?? pretty(key)}</span>
              <strong>{display(value)}</strong>
            </div>
          ))}
      </div>
      <div className="eda-overview-grid">
        <Card
          title="Recommended charts"
          note="Based on the types, cardinality and observed values in this version."
        >
          <div className="eda-suggestions">
            {data.recommendations.map((suggestion, i) => {
              const item = catalog.find((chart) => chart.id === suggestion.chart);
              return item ? (
                <button
                  key={i}
                  type="button"
                  onClick={() => pick(item, suggestion)}
                  className="eda-suggestion"
                >
                  <div className="eda-icon-box">
                    <BarChart3 size={17} />
                  </div>
                  <div>
                    <strong>{item.name}</strong>
                    <span>{suggestion.reason}</span>
                  </div>
                  <ArrowRight size={15} />
                </button>
              ) : null;
            })}
            {!data.recommendations.length && <Empty title="No chart recommendations for this filter" />}
          </div>
        </Card>
        <Card title="Column profile">
          <div className="card-body stack">
            <Field title="Inspect column">
              <Select
                value={selected?.name ?? ""}
                options={data.columns.map((item) => [item.name, item.name])}
                onChange={setColumn}
              />
            </Field>
            {selected && <ColumnCard column={selected} />}
          </div>
        </Card>
      </div>
      <div className="eda-overview-grid">
        <Card title="Dataset composition">
          <div className="card-body">
            <Metrics
              values={Object.fromEntries(Object.entries(values).filter(([key]) => !important.has(key)))}
            />
          </div>
        </Card>
        <Card title="Data observations">
          <div className="card-body">
            {data.insights.length ? (
              <ul className="eda-chart-notes">
                {data.insights.slice(0, 12).map((item, i) => (
                  <li key={i}>{item}</li>
                ))}
              </ul>
            ) : (
              <p className="muted">No observations triggered the profile rules for this selection.</p>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}

export function EdaStudio({ context, entry }: { context: Context; entry: string }) {
  const [incomingId, incomingVersion] = entry.split(".");
  const [datasetId, setDataset] = useState(incomingId || context.dataset?.id || "");
  const dataset = context.datasets.find((item) => item.id === datasetId) ?? context.dataset;
  const [selectedVersion, setVersion] = useState(incomingVersion ?? "");
  const version = selectedVersion || dataset?.current || "";
  const versions = useApi<Version[]>(dataset ? `/datasets/${dataset.id}/versions` : null);
  const catalogQuery = useApi<Item[]>("/eda/catalog");
  const boards = useApi<Board[]>(version ? `/eda/dashboards?version=${version}` : null);
  const [tab, setTab] = useState("Overview");
  const [target, setTarget] = useState("");
  const [filters, setFilters] = useState<Filter[]>(none);
  const debounced = useDebounced(JSON.stringify(filters));
  const scope = useMemo(
    () => ({ filters: JSON.parse(debounced) as Filter[], target }),
    [debounced, target],
  );
  const profile = useQuery({
    queryKey: ["eda-profile", version, scope],
    enabled: Boolean(version),
    staleTime: 300_000,
    retry: false,
    queryFn: ({ signal }) => request<Profile>(`/eda/versions/${version}/profile`, "POST", scope, signal),
  });
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState("any");
  const [draft, setDraft] = useState<Spec>();
  const [applied, setApplied] = useState<Spec>();
  const [board, setBoard] = useState<{ id?: string; name: string; charts: Slot[] }>({
    name: "Untitled analysis",
    charts: [],
  });
  const [editing, setEditing] = useState("");
  const [remove, setRemove] = useState(false);
  const [job, setJob] = useState("");
  const [error, setError] = useState<unknown>();
  const [rows, setRows] = useState<Row[]>([]);
  const [busy, setBusy] = useState(false);
  const catalog = catalogQuery.data ?? [];
  const columns = profile.data?.columns ?? [];
  const entryChart = catalog.find((item) => item.id === draft?.chart);
  const available = (item: Item) =>
    Object.values(item.required).every((type) =>
      columns.some((col) => eligible(col, type) || (type === "time" && col.kind === "cat")),
    ) &&
    columns.filter((col) => eligible(col, item.feature_type)).length >= item.minimum_features &&
    (item.family !== "target" || Boolean(target));
  const visible = catalog.filter(
    (item) =>
      (tab === "Chart Builder" || item.category === tab) &&
      `${item.name} ${item.description}`.toLowerCase().includes(query.toLowerCase()) &&
      (kind === "any" ||
        [
          ...Object.values(item.required),
          ...Object.values(item.optional),
          item.minimum_features ? item.feature_type : "",
        ].includes(kind)),
  );
  const jobResult = useApi<JobResult<Figure>>(job ? `/jobs/${job}` : null, 650);
  const jobActive = job && (!jobResult.data || ["queued", "running"].includes(jobResult.data.status));
  const inspectRows = useCallback(
    (ids: number[]) => {
      request<Rows>(`/eda/versions/${version}/inspect`, "POST", ids)
        .then((result) => setRows(result.items))
        .catch(setError);
    },
    [version],
  );

  function resetAnalysis() {
    setDraft(undefined);
    setApplied(undefined);
    setTarget("");
    setFilters(none);
    setRows([]);
    setJob("");
    setBoard({ name: "Untitled analysis", charts: [] });
    setEditing("");
    setError(undefined);
  }
  function pick(item: Item, rec?: Suggestion) {
    const config = initialSpec(item, columns, rec);
    setDraft(config);
    setApplied(
      available(item) && Object.keys(item.required).every((role) => config.columns[role])
        ? config
        : undefined,
    );
    setEditing("");
    setJob("");
    setRows([]);
    if (tab !== "Chart Builder") setTab(item.category);
  }
  function go(next: string) {
    setTab(next);
    setQuery("");
    setKind("any");
    setRows([]);
    setJob("");
    setError(undefined);
    if (
      !["Overview", "Saved Dashboards", "Chart Builder", "EDA Report", "Model Analysis"].includes(next)
    ) {
      const selected = catalog.find((item) => item.category === next && available(item));
      const config = selected ? initialSpec(selected, columns) : undefined;
      setDraft(config);
      setApplied(
        config && selected && Object.keys(selected.required).every((role) => config.columns[role])
          ? config
          : undefined,
      );
      setEditing("");
    }
  }
  function formData(): Board {
    return { name: board.name, charts: board.charts, filters, target, version };
  }
  function add(draft: Spec) {
    if (!editing && board.charts.length >= 12) {
      setError(new Error("A dashboard can hold up to 12 charts."));
      return;
    }
    setBoard((previous) => ({
      ...previous,
      charts: editing
        ? previous.charts.map((slot) => (slot.key === editing ? { ...slot, config: draft } : slot))
        : [...previous.charts, { key: crypto.randomUUID(), config: draft, width: "half", height: 350 }],
    }));
    setEditing("");
    context.notify("Chart added to the dashboard. Save the dashboard to keep it.");
  }
  async function save() {
    setBusy(true);
    setError(undefined);
    try {
      const body = formData();
      const saved = await request<Board>(
        board.id ? `/eda/dashboards/${board.id}` : "/eda/dashboards",
        board.id ? "PATCH" : "POST",
        body,
      );
      setBoard(saved);
      setRemove(false);
      context.notify("Dashboard saved");
    } catch (reason) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  }
  function load(saved: Board) {
    setBoard(saved);
    setTarget(saved.target);
    setFilters(saved.filters);
    setRows([]);
    setDraft(undefined);
    setApplied(undefined);
    setEditing("");
    setRemove(false);
  }
  async function drop() {
    setError(undefined);
    try {
      if (board.id) await request(`/eda/dashboards/${board.id}`, "DELETE");
      setBoard({ name: "Untitled analysis", charts: [] });
      setRemove(false);
      context.notify("Dashboard deleted");
    } catch (reason) {
      setError(reason);
    }
  }
  async function enqueue() {
    if (!draft) return;
    setError(undefined);
    try {
      const response = await request<Job>(
        `/eda/versions/${version}/analysis`,
        "POST",
        withScope(draft, scope),
      );
      setJob(response.id);
      setApplied(draft);
    } catch (reason) {
      setError(reason);
    }
  }
  function patchSlot(key: string, patch: Partial<Slot>) {
    setBoard((prev) => ({
      ...prev,
      charts: prev.charts.map((slot) => (slot.key === key ? { ...slot, ...patch } : slot)),
    }));
  }
  function move(i: number, delta: number) {
    const copy = [...board.charts];
    [copy[i], copy[i + delta]] = [copy[i + delta], copy[i]];
    setBoard({ ...board, charts: copy });
  }
  const shown = applied ? withScope(applied, scope) : undefined;
  const reportButtons = ["html", "pdf", "ipynb", "csv", "json"];
  const scopeError = profile.error || catalogQuery.error || error;
  return (
    <div className="stack eda-studio">
      <Heading
        title="EDA Studio"
        subtitle="Profile a dataset, investigate patterns, and save a versioned analysis."
        actions={
          <>
            <Button onClick={() => go("Saved Dashboards")}>
              <Save size={15} /> Dashboards
            </Button>
            <Button variant="primary" onClick={() => go("Chart Builder")}>
              <Plus size={16} /> Build chart
            </Button>
          </>
        }
      />
      {scopeError ? <ErrorBox error={scopeError} /> : null}
      {!dataset ? (
        <Card>
          <Empty title="Import a dataset to start exploring">
            <Button onClick={() => context.go("datasets", "upload")}>
              <Database size={16} /> Import dataset
            </Button>
          </Empty>
        </Card>
      ) : (
        <>
          <Card className="eda-source">
            <div className="eda-source-fields">
              <Field title="Dataset">
                <Select
                  value={dataset.id}
                  options={context.datasets.map((d) => [d.id, d.name])}
                  onChange={(id) => {
                    setDataset(id);
                    setVersion("");
                    resetAnalysis();
                    setTab("Overview");
                  }}
                />
              </Field>
              <Field title="Version">
                <Select
                  value={version}
                  options={(versions.data ?? []).map((v) => [
                    v.id,
                    v.id === dataset.current
                      ? `Current · ${v.id.slice(0, 8)}`
                      : `Snapshot · ${v.id.slice(0, 8)}`,
                  ])}
                  onChange={(id) => {
                    setVersion(id);
                    resetAnalysis();
                    setTab("Overview");
                  }}
                />
              </Field>
              <Field title="Target">
                <Select
                  value={target}
                  placeholder="Select target"
                  options={columns.map((c) => [c.name, c.name])}
                  onChange={(value) => {
                    setTarget(value);
                    setJob("");
                    setRows([]);
                  }}
                />
              </Field>
            </div>
            <Filters
              columns={columns}
              value={filters}
              change={(next) => {
                setFilters(next);
                setJob("");
                setRows([]);
              }}
            />
          </Card>
          <nav className="eda-tabs" aria-label="EDA analysis sections">
            {sections.map((section) => (
              <button
                key={section}
                type="button"
                aria-current={tab === section ? "page" : undefined}
                onClick={() => go(section)}
              >
                {section}
              </button>
            ))}
          </nav>
          {tab === "Overview" &&
            (profile.data ? (
              <Overview data={profile.data} catalog={catalog} pick={pick} />
            ) : (
              <Pending />
            ))}
          {tab === "Saved Dashboards" && (
            <>
              <Card
                title="Saved dashboards"
                note="Dashboard definitions stay attached to this immutable dataset version."
              >
                <div className="card-body stack">
                  <div className="eda-board-tools">
                    <Field title="Open saved dashboard">
                      <Select
                        value={board.id ?? ""}
                        placeholder="Choose dashboard"
                        options={(boards.data ?? []).flatMap((item) =>
                          item.id ? [[item.id, item.name] as [string, string]] : [],
                        )}
                        onChange={(id) => {
                          const found = boards.data?.find((item) => item.id === id);
                          if (found) load(found);
                        }}
                      />
                    </Field>
                    <Field title="Dashboard name">
                      <input
                        value={board.name}
                        maxLength={120}
                        onChange={(e) => setBoard({ ...board, name: e.target.value })}
                      />
                    </Field>
                  </div>
                  <div className="actions">
                    <Button
                      variant="primary"
                      disabled={!board.name.trim() || busy}
                      onClick={() => void save()}
                    >
                      <Save size={15} /> Save dashboard
                    </Button>
                    <Button onClick={() => setBoard({ name: "Untitled analysis", charts: [] })}>
                      New dashboard
                    </Button>
                    {board.id && (
                      <Button onClick={() => setRemove(!remove)}>
                        <Trash2 size={15} /> Delete dashboard
                      </Button>
                    )}
                    {remove && <Button onClick={() => void drop()}>Confirm deletion</Button>}
                  </div>
                </div>
              </Card>
              {board.charts.length ? (
                <div className="eda-board-grid">
                  {board.charts.map((slot, i) => (
                    <div className={slot.width === "full" ? "eda-board-wide" : ""} key={slot.key}>
                      <Card>
                        <div className="eda-slot-tools actions">
                          <Button aria-label="Move chart up" disabled={!i} onClick={() => move(i, -1)}>
                            <ArrowUp size={14} />
                          </Button>
                          <Button
                            aria-label="Move chart down"
                            disabled={i === board.charts.length - 1}
                            onClick={() => move(i, 1)}
                          >
                            <ArrowDown size={14} />
                          </Button>
                          <Button
                            onClick={() =>
                              patchSlot(slot.key, { width: slot.width === "full" ? "half" : "full" })
                            }
                          >
                            {slot.width === "full" ? "Half width" : "Full width"}
                          </Button>
                          <label className="eda-range">
                            Height{" "}
                            <input
                              type="range"
                              aria-label="Chart height"
                              min={260}
                              max={700}
                              step={20}
                              value={slot.height}
                              onChange={(e) => patchSlot(slot.key, { height: Number(e.target.value) })}
                            />
                          </label>
                          <Button
                            onClick={() => {
                              setDraft(slot.config);
                              setApplied(slot.config);
                              setEditing(slot.key);
                              setTab("Chart Builder");
                            }}
                          >
                            Edit / Rename
                          </Button>
                          <Button
                            aria-label="Duplicate chart"
                            disabled={board.charts.length >= 12}
                            onClick={() =>
                              setBoard({
                                ...board,
                                charts: [...board.charts, { ...slot, key: crypto.randomUUID() }],
                              })
                            }
                          >
                            <Copy size={14} />
                          </Button>
                          <Button
                            aria-label="Remove chart"
                            onClick={() =>
                              setBoard({
                                ...board,
                                charts: board.charts.filter((entry) => entry.key !== slot.key),
                              })
                            }
                          >
                            <Trash2 size={14} />
                          </Button>
                        </div>
                        <ChartView
                          version={version}
                          theme={context.theme}
                          spec={withScope(slot.config, scope)}
                          height={slot.height}
                          onInspect={inspectRows}
                        />
                      </Card>
                    </div>
                  ))}
                </div>
              ) : (
                <Card>
                  <Empty title="Dashboard is empty">
                    <Button onClick={() => go("Chart Builder")}>Open Chart Builder</Button>
                  </Empty>
                </Card>
              )}
            </>
          )}
          {tab === "Model Analysis" && <ModelPanel theme={context.theme} />}
          {tab === "EDA Report" && (
            <Card
              title="Export an EDA report"
              note="Reports include the active version, profile, findings and selected charts."
            >
              <div className="card-body stack">
                <Metrics
                  values={{
                    rows: profile.data?.rows ?? dataset.rows,
                    charts: board.charts.length,
                    version: version.slice(0, 8),
                  }}
                />
                <div className="actions">
                  {reportButtons.map((format) => (
                    <Button
                      key={format}
                      disabled={busy}
                      onClick={async () => {
                        setBusy(true);
                        setError(undefined);
                        try {
                          await download(
                            `/eda/reports/${format}`,
                            formData(),
                            format === "json"
                              ? "eda-dashboard.json"
                              : format === "csv"
                                ? "eda-summary.csv"
                                : `eda-report.${format}`,
                          );
                        } catch (reason) {
                          setError(reason);
                        } finally {
                          setBusy(false);
                        }
                      }}
                    >
                      <Download size={15} /> {format.toUpperCase()}
                    </Button>
                  ))}
                </div>
                {busy && (
                  <p className="muted" role="status">
                    Generating the report…
                  </p>
                )}
              </div>
            </Card>
          )}
          {!["Overview", "Saved Dashboards", "EDA Report", "Model Analysis"].includes(tab) && (
            <div className="eda-builder">
              <Card title="Chart catalog" note={`${visible.length} in this view`}>
                <div className="eda-catalog-search stack">
                  <label className="search-field">
                    <Search size={15} />
                    <input
                      aria-label="Search charts"
                      placeholder="Search charts"
                      value={query}
                      onChange={(event) => setQuery(event.target.value)}
                    />
                  </label>
                  <Select
                    value={kind}
                    onChange={setKind}
                    options={[
                      ["any", "All column types"],
                      ["num", "Numerical"],
                      ["cat", "Categorical"],
                      ["time", "Time"],
                    ]}
                  />
                </div>
                <div className="eda-catalog-list">
                  {visible.map((item) => (
                    <button
                      className={draft?.chart === item.id ? "current" : ""}
                      key={item.id}
                      type="button"
                      aria-pressed={draft?.chart === item.id}
                      disabled={!available(item)}
                      title={item.description}
                      onClick={() => pick(item)}
                    >
                      <ChartNoAxesCombined size={15} />
                      <span>{item.name}</span>
                    </button>
                  ))}
                  {!visible.length && <p className="muted">No matching charts.</p>}
                </div>
              </Card>
              <div className="stack">
                {entryChart && draft ? (
                  <Card
                    title={entryChart.name}
                    note={entryChart.description}
                    action={<Badge>{entryChart.category}</Badge>}
                  >
                    <div className="card-body stack">
                      <Configuration
                        item={entryChart}
                        draft={draft}
                        columns={columns}
                        change={setDraft}
                      />
                      <div className="actions">
                        <Button
                          variant="primary"
                          disabled={Boolean(jobActive)}
                          onClick={() => {
                            setApplied(draft);
                            setJob("");
                            setRows([]);
                          }}
                        >
                          <FlaskConical size={15} /> Apply chart
                        </Button>
                        <Button disabled={Boolean(jobActive)} onClick={() => void enqueue()}>
                          Run in worker
                        </Button>
                        <Button onClick={() => add(draft)}>
                          <Plus size={15} />
                          {editing ? "Update dashboard chart" : "Add to dashboard"}
                        </Button>
                      </div>
                    </div>
                  </Card>
                ) : (
                  <Card>
                    <Empty
                      title={
                        tab === "Target"
                          ? "Select a target in the dataset controls"
                          : "Select a compatible chart from the catalog"
                      }
                    />
                  </Card>
                )}
                {jobActive ? (
                  <Card title="Background analysis">
                    <div className="card-body stack">
                      <p role="status">{jobResult.data?.logs.at(-1) ?? "Queued…"}</p>
                      <Button
                        onClick={() =>
                          request<Job>(`/jobs/${job}/cancel`, "POST")
                            .then(() => jobResult.refetch())
                            .catch(setError)
                        }
                      >
                        Cancel analysis
                      </Button>
                    </div>
                  </Card>
                ) : null}
                {job && jobResult.data?.status === "failed" ? (
                  <ErrorBox error={jobResult.data.error ?? "Background analysis failed."} />
                ) : null}
                {shown && (!job || jobResult.data?.status === "completed") && (
                  <Card>
                    <ChartView
                      version={version}
                      spec={shown}
                      theme={context.theme}
                      onInspect={inspectRows}
                      computed={jobResult.data?.result}
                    />
                  </Card>
                )}
              </div>
            </div>
          )}
          {rows.length > 0 && (
            <Card
              title="Selected source rows"
              note={`${rows.length} original dataset records linked to the chart.`}
              action={
                <div className="actions">
                  <Button
                    disabled={filters.length >= 12}
                    onClick={() => {
                      setFilters([
                        ...filters.filter((item) => item.operator !== "in_ids"),
                        {
                          column: "__sample_id",
                          operator: "in_ids",
                          value: rows.map((row) => row.__sample_id).join(","),
                        },
                      ]);
                      setJob("");
                      setRows([]);
                    }}
                  >
                    Filter to selected rows
                  </Button>
                  {tab === "Outliers" && version === dataset.current && (
                    <Button
                      onClick={() =>
                        context.prepareRows(
                          dataset.id,
                          version,
                          rows.flatMap((row) =>
                            typeof row.__sample_id === "number" ? [row.__sample_id] : [],
                          ),
                        )
                      }
                    >
                      Draft removal in Prepare
                    </Button>
                  )}
                  <Button onClick={() => setRows([])}>Clear selection</Button>
                </div>
              }
            >
              <div className="card-body">
                <DataTable rows={rows} columns={Object.keys(rows[0])} />
              </div>
            </Card>
          )}
        </>
      )}
    </div>
  );
}

type ModelCatalog = {
  task: string;
  version: string;
  charts: { id: string; background: boolean }[];
  features: string[];
  metrics: string[];
  labels: (string | number | boolean)[];
};
type ModelRequest = {
  chart: string;
  run: string;
  comparisons?: string[];
  feature?: string;
  metric?: string;
  label?: number;
  group?: string;
  explanation?: string;
  parameter?: string;
  values?: number[];
};
type ExplainJob = Job & { payload?: { experiment?: string }; result?: { features?: string[] } };

function ModelPanel({ theme }: { theme: string }) {
  const runs = useApi<Page<Run>>("/experiments?status=completed&size=100");
  const [run, setRun] = useState("");
  const definition = useApi<ModelCatalog>(run ? `/eda/models/${run}/catalog` : null);
  const [chart, setChart] = useState("");
  const [feature, setFeature] = useState("");
  const [metric, setMetric] = useState("");
  const [cluster, setCluster] = useState("");
  const [label, setLabel] = useState(0);
  const [explanation, setExplanation] = useState("");
  const explanations = useApi<ExplainJob[]>(run ? "/jobs?kind=explain" : null);
  const savedExplanation = useApi<ExplainJob>(explanation ? `/jobs/${explanation}` : null);
  const [parameter, setParameter] = useState("");
  const [values, setValues] = useState("");
  const [comparisons, setComparisons] = useState<string[]>([]);
  const [job, setJob] = useState("");
  const [applied, setApplied] = useState<ModelRequest>();
  const [computed, setComputed] = useState<Figure>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const [rows, setRows] = useState<Row[]>([]);
  const jobResult = useApi<JobResult<Figure>>(job ? `/jobs/${job}` : null, 700);
  const background = definition.data?.charts.find((item) => item.id === chart)?.background;
  const output = computed ?? jobResult.data?.result;
  const explaining = chart.startsWith("shap_") || chart === "permutation_importance";
  const comparing = [
    "metric_comparison",
    "cv_box",
    "cv_violin",
    "training_time",
    "performance_complexity",
    "model_ranking",
    "hyperparameter_sensitivity",
    "baseline_variant",
    "metric_delta",
    "feature_removal",
    "feature_addition",
    "preprocessing_comparison",
    "hyperparameter_impact",
  ].includes(chart);
  const needsFeature = [
    "residual_feature",
    "group_error",
    "partial_dependence",
    "ice",
    "shap_dependence",
  ].includes(chart);
  const withParameter = ["hyperparameter_sensitivity", "validation_curve"].includes(chart);

  function choose(id: string) {
    setRun(id);
    setChart("");
    setFeature("");
    setMetric("");
    setCluster("");
    setLabel(0);
    setExplanation("");
    setParameter("");
    setValues("");
    setComparisons([]);
    setComputed(undefined);
    setJob("");
    setRows([]);
    setError(undefined);
  }
  async function submit() {
    setBusy(true);
    setError(undefined);
    setComputed(undefined);
    setJob("");
    setRows([]);
    const parsed = values.trim() ? values.split(",").map((value) => Number(value.trim())) : [];
    if (parsed.some((value) => !Number.isFinite(value))) {
      setError(new Error("Enter comma-separated numeric values."));
      setBusy(false);
      return;
    }
    const config: ModelRequest = {
      run,
      chart,
      feature,
      metric,
      group: cluster,
      label,
      explanation,
      parameter,
      values: parsed,
      comparisons,
    };
    setApplied(config);
    try {
      if (background) {
        const next = await request<Job>("/eda/model-analysis", "POST", config);
        setJob(next.id);
      } else {
        setComputed(await request<Figure>("/eda/model-figure", "POST", config));
      }
    } catch (reason) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  }
  const version = output?.version ?? "";
  const onInspect = useCallback(
    (ids: number[]) => {
      if (version)
        request<Rows>(`/eda/versions/${version}/inspect`, "POST", ids)
          .then((result) => setRows(result.items))
          .catch(setError);
    },
    [version],
  );
  return (
    <div className="stack">
      <Card
        title="Experiment visualization"
        note="Build figures from persisted evaluations, fitted pipelines and explanation jobs."
      >
        <div className="card-body stack">
          <ErrorBox
            error={
              error ??
              definition.error ??
              (jobResult.data?.status === "failed" ? jobResult.data.error : undefined)
            }
          />
          <div className="eda-field-grid">
            <Field title="Experiment">
              <Select
                value={run}
                placeholder="Select completed run"
                onChange={choose}
                options={(runs.data?.items ?? []).map((row) => [row.id, row.name])}
              />
            </Field>
            <Field title="Analysis">
              <Select
                value={chart}
                placeholder="Select analysis"
                options={(definition.data?.charts ?? []).map((item) => item.id)}
                onChange={(value) => {
                  setChart(value);
                  setFeature("");
                  setRows([]);
                  setComputed(undefined);
                  setJob("");
                }}
              />
            </Field>
            {comparing && (
              <Field title="Metric">
                <Select
                  value={metric}
                  placeholder="Automatic"
                  options={definition.data?.metrics ?? []}
                  onChange={setMetric}
                />
              </Field>
            )}
            {needsFeature && (
              <Field title="Feature">
                <Select
                  value={feature}
                  placeholder="Choose feature"
                  onChange={setFeature}
                  options={
                    (explaining
                      ? savedExplanation.data?.result?.features
                      : (definition.data?.features ?? [])
                    )?.map((name) => [name, name] as [string, string]) ?? []
                  }
                />
              </Field>
            )}
            {Boolean(definition.data?.labels.length) && (
              <Field title="Class">
                <Select
                  value={String(label)}
                  onChange={(value) => setLabel(Number(value))}
                  options={definition.data?.labels.map((item, i) => [String(i), String(item)]) ?? []}
                />
              </Field>
            )}
            {definition.data?.task === "clustering" && (
              <Field title="Cluster filter">
                <input
                  value={cluster}
                  onChange={(event) => setCluster(event.target.value)}
                  placeholder="All clusters"
                />
              </Field>
            )}
            {explaining && (
              <Field title="Saved explanation">
                <Select
                  value={explanation}
                  placeholder="Choose SHAP job"
                  onChange={setExplanation}
                  options={(explanations.data ?? [])
                    .filter((item) => item.status === "completed" && item.payload?.experiment === run)
                    .map((item) => [item.id, `${item.name} · ${item.id.slice(0, 8)}`])}
                />
              </Field>
            )}
            {withParameter && (
              <Field title="Hyperparameter">
                <input
                  placeholder="e.g. max_depth"
                  value={parameter}
                  onChange={(event) => setParameter(event.target.value)}
                />
              </Field>
            )}
            {chart === "validation_curve" && (
              <Field title="Trial values">
                <input
                  placeholder="1, 3, 5"
                  value={values}
                  onChange={(event) => setValues(event.target.value)}
                />
              </Field>
            )}
          </div>
          {comparing && (
            <details className="eda-filters">
              <summary>
                Compare experiments <span>{comparisons.length} selected</span>
              </summary>
              <div className="eda-checks">
                {(runs.data?.items ?? [])
                  .filter((item) => item.id !== run)
                  .map((item) => (
                    <label className="check" key={item.id}>
                      <input
                        type="checkbox"
                        checked={comparisons.includes(item.id)}
                        onChange={(event) =>
                          setComparisons(
                            event.target.checked
                              ? [...comparisons, item.id].slice(0, 5)
                              : comparisons.filter((id) => id !== item.id),
                          )
                        }
                      />
                      {item.name}
                    </label>
                  ))}
              </div>
            </details>
          )}
          <div className="actions">
            <Button
              variant="primary"
              disabled={!chart || !run || busy || (explaining && !explanation)}
              onClick={() => void submit()}
            >
              <FlaskConical size={15} />
              {background ? "Run model analysis in worker" : "Show model chart"}
            </Button>
          </div>
          {job && !output && jobResult.data?.status !== "failed" && (
            <div className="stack">
              <p role="status">{jobResult.data?.logs.at(-1) ?? "Queued…"}</p>
              {jobResult.data?.status !== "cancelled" && (
                <Button
                  onClick={() =>
                    request<Job>(`/jobs/${job}/cancel`, "POST")
                      .then(() => jobResult.refetch())
                      .catch(setError)
                  }
                >
                  Cancel analysis
                </Button>
              )}
            </div>
          )}
        </div>
      </Card>
      {output && applied && (
        <Card>
          <ChartView
            version={output.version}
            spec={{ chart, columns: {}, features: [], filters: [], target: "" }}
            computed={output}
            modelExport={applied}
            theme={theme}
            onInspect={onInspect}
          />
        </Card>
      )}
      {rows.length > 0 && (
        <Card title="Selected evaluation rows">
          <div className="card-body">
            <DataTable rows={rows} columns={Object.keys(rows[0])} />
          </div>
        </Card>
      )}
    </div>
  );
}
