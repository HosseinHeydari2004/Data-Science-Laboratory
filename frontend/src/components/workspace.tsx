"use client";
import {
  Profiler,
  useCallback,
  useEffect,
  useMemo,
  useState,
  type ProfilerOnRenderCallback,
} from "react";
import { QueryClient, QueryClientProvider, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  Box,
  Braces,
  ChartNoAxesCombined,
  ChevronRight,
  CircleCheck,
  CircleX,
  Database,
  FileBarChart,
  FlaskConical,
  GitBranch,
  Layers3,
  LayoutDashboard,
  Menu,
  Moon,
  PanelLeftClose,
  Radar,
  Settings as SettingsIcon,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Upload,
  Workflow,
  X,
  Zap,
} from "lucide-react";
import dynamic from "next/dynamic";
import {
  Badge,
  Button,
  Card,
  Empty,
  ErrorBox,
  Heading,
  LinkButton,
  Metrics,
  Pending,
  pretty,
  useApi,
} from "./common";
import { Chart, colors } from "./chart";
import { RunTable } from "./run-table";
import type { Config, Dataset, Run } from "./types";

const Datasets = dynamic(() => import("./datasets").then((module) => module.Datasets), {
  loading: Pending,
  ssr: false,
});
const EdaStudio = dynamic(() => import("./eda/studio").then((module) => module.EdaStudio), {
  loading: Pending,
  ssr: false,
});
const Prepare = dynamic(() => import("./datasets").then((module) => module.Prepare), {
  loading: Pending,
  ssr: false,
});
const Train = dynamic(() => import("./train").then((module) => module.Train), {
  loading: Pending,
  ssr: false,
});
const Ablation = dynamic(() => import("./experiments").then((module) => module.Ablation), {
  loading: Pending,
  ssr: false,
});
const Experiments = dynamic(() => import("./experiments").then((module) => module.Experiments), {
  loading: Pending,
  ssr: false,
});
const RunDetail = dynamic(() => import("./experiments").then((module) => module.RunDetail), {
  loading: Pending,
  ssr: false,
});
const Explain = dynamic(() => import("./advanced").then((module) => module.Explain), {
  loading: Pending,
  ssr: false,
});
const Optimize = dynamic(() => import("./advanced").then((module) => module.Optimize), {
  loading: Pending,
  ssr: false,
});
const Predict = dynamic(() => import("./advanced").then((module) => module.Predict), {
  loading: Pending,
  ssr: false,
});
const Registry = dynamic(() => import("./advanced").then((module) => module.Registry), {
  loading: Pending,
  ssr: false,
});
const Reports = dynamic(() => import("./advanced").then((module) => module.Reports), {
  loading: Pending,
  ssr: false,
});

export type Context = {
  datasets: Dataset[];
  dataset?: Dataset;
  setDataset: (id: string) => void;
  prepareRows: (datasetId: string, version: string, rows: number[]) => void;
  go: (page: string, detail?: string) => void;
  openRun: (id: string) => void;
  trainFrom: (config: Config) => void;
  refresh: () => void;
  notify: (message: string) => void;
  theme: string;
};
const groups = [
  {
    title: "Workspace",
    items: [
      ["overview", "Overview", LayoutDashboard],
      ["datasets", "Datasets", Database],
      ["eda", "EDA Studio", ChartNoAxesCombined],
      ["prepare", "Prepare", SlidersHorizontal],
      ["train", "Train", Zap],
      ["experiments", "Experiments", FlaskConical],
    ],
  },
  {
    title: "Research",
    items: [
      ["ablation", "Ablation Lab", GitBranch],
      ["clustering", "Clustering", Radar],
      ["explain", "Explainability", Sparkles],
      ["optimize", "Optuna", ChartNoAxesCombined],
    ],
  },
  {
    title: "Delivery",
    items: [
      ["models", "Model Registry", Box],
      ["predict", "Predict", Braces],
      ["reports", "Reports", FileBarChart],
      ["settings", "Settings", SettingsIcon],
    ],
  },
] as const;
const navigation = [...groups[0].items, ...groups[1].items, ...groups[2].items];
type Dashboard = {
  datasets: number;
  versions: number;
  experiments: number;
  completed: number;
  failed: number;
  models: number;
  recent: Run[];
  groups: { runs: number; task: string; best: string }[];
  activity: { date: string; datasets: number; training: number }[];
};
const dashboardStats = [
  ["Datasets", "datasets", Database, "purple"],
  ["Dataset versions", "versions", Layers3, "blue"],
  ["Total experiments", "experiments", FlaskConical, "pink"],
  ["Completed runs", "completed", CircleCheck, "green"],
  ["Failed runs", "failed", CircleX, "orange"],
  ["Registered models", "models", Box, "blue"],
] as const;

export function Workspace() {
  const [query] = useState(
    () => new QueryClient({ defaultOptions: { queries: { retry: 1, staleTime: 500 } } }),
  );
  return (
    <QueryClientProvider client={query}>
      <Shell />
    </QueryClientProvider>
  );
}
const recordRender: ProfilerOnRenderCallback = (id, phase, actualDuration, _baseDuration, startTime) => {
  performance.measure(`lab:react:${id}:${phase}`, { start: startTime, duration: actualDuration });
};

function Shell() {
  const [route, setRoute] = useState(["overview", ""]);
  const [theme, setTheme] = useState("dark");
  const [collapsed, setCollapsed] = useState(false);
  const [mobile, setMobile] = useState(false);
  const [datasetId, setDataset] = useState("");
  const [toast, setToast] = useState("");
  const [template, setTemplate] = useState<Config>();
  const [preparation, setPreparation] = useState<{
    datasetId: string;
    version: string;
    rows: number[];
  }>();
  const cache = useQueryClient();
  const datasets = useApi<Dataset[]>("/datasets");
  const health = useApi<{ status: string }>("/health", 10000);
  const refresh = useCallback(() => {
    void cache.invalidateQueries({
      predicate: (query) =>
        typeof query.queryKey[0] !== "string" || !query.queryKey[0].startsWith("/versions/"),
    });
  }, [cache]);
  const notify = useCallback(
    (message: string) => {
      setToast(message);
      refresh();
    },
    [refresh],
  );
  useEffect(() => {
    function read() {
      const [page, detail] = location.hash.slice(1).split("/");
      setRoute([page || "overview", detail || ""]);
    }
    read();
    window.addEventListener("hashchange", read);
    const restoreTheme = window.setTimeout(() => {
      const saved = localStorage.getItem("lablator-theme");
      if (saved === "light") {
        setTheme(saved);
        document.documentElement.dataset.theme = saved;
      }
    }, 0);
    return () => {
      window.clearTimeout(restoreTheme);
      window.removeEventListener("hashchange", read);
    };
  }, []);
  useEffect(() => {
    if (!toast) return;
    const timeout = window.setTimeout(() => setToast(""), 3300);
    return () => window.clearTimeout(timeout);
  }, [toast]);
  const go = useCallback((page: string, detail = "") => {
    location.hash = page + (detail ? `/${detail}` : "");
    setRoute([page, detail]);
    setMobile(false);
    window.scrollTo(0, 0);
  }, []);
  const openRun = useCallback((id: string) => go("experiment", id), [go]);
  const trainFrom = useCallback(
    (config: Config) => {
      setTemplate(config);
      go("train", "template");
    },
    [go],
  );
  const prepareRows = useCallback(
    (datasetId: string, version: string, rows: number[]) => {
      setDataset(datasetId);
      setPreparation({ datasetId, version, rows });
      go("prepare", "selection");
    },
    [go],
  );
  const all = useMemo(() => datasets.data ?? [], [datasets.data]);
  const dataset = all.find((row) => row.id === datasetId) ?? all[0];
  const context = {
    datasets: all,
    dataset,
    setDataset,
    prepareRows,
    go,
    openRun,
    trainFrom,
    refresh,
    notify,
    theme,
  };
  const [page, detail] = route;
  const title =
    navigation.find((item) => item[0] === page)?.[1] ??
    (page === "experiment" ? "Experiment details" : "Overview");
  function toggleTheme() {
    const next = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("lablator-theme", next);
    setTheme(next);
  }
  let content;
  switch (page) {
    case "datasets":
      content = <Datasets key={detail} context={context} importOpen={detail === "upload"} />;
      break;
    case "eda":
      content = <EdaStudio key={detail} entry={detail} context={context} />;
      break;
    case "prepare":
      content = (
        <Prepare
          key={detail}
          context={context}
          initialRows={
            detail === "selection" &&
            preparation?.datasetId === dataset?.id &&
            preparation?.version === dataset?.current
              ? preparation?.rows
              : undefined
          }
        />
      );
      break;
    case "train":
      content = (
        <Train key={detail} context={context} initial={detail === "template" ? template : undefined} />
      );
      break;
    case "clustering":
      content = <Train context={context} cluster />;
      break;
    case "experiments":
      content = <Experiments context={context} tab={detail} />;
      break;
    case "experiment":
      content = <RunDetail key={detail} context={context} id={detail} />;
      break;
    case "ablation":
      content = <Ablation context={context} />;
      break;
    case "explain":
      content = <Explain context={context} />;
      break;
    case "optimize":
      content = <Optimize context={context} />;
      break;
    case "models":
      content = <Registry key={detail} context={context} source={detail} />;
      break;
    case "predict":
      content = <Predict key={detail} context={context} source={detail} />;
      break;
    case "reports":
      content = <Reports context={context} />;
      break;
    case "settings":
      content = <Settings theme={theme} toggle={toggleTheme} />;
      break;
    default:
      content = <Overview context={context} />;
  }
  return (
    <div className={`shell ${collapsed ? "collapsed" : ""} ${mobile ? "mobile-open" : ""}`}>
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <FlaskConical size={22} strokeWidth={2.25} />
          </div>
          <div className="brand-text">
            <strong>ML Lablator</strong>
            <span>Machine learning workspace</span>
          </div>
        </div>
        <div className="nav-groups">
          {groups.map((group) => (
            <div className="nav-group" key={group.title}>
              <span>{group.title}</span>
              {group.items.map(([key, label, Icon]) => (
                <button
                  type="button"
                  className={`nav-link ${page === key || (page === "experiment" && key === "experiments") ? "current" : ""}`}
                  key={key}
                  onClick={() => go(key)}
                  title={label}
                >
                  <Icon size={17} />
                  <span>{label}</span>
                  {page === key && <span className="current-dot" />}
                </button>
              ))}
            </div>
          ))}
        </div>
        <div className="sidebar-bottom">
          <div className="workspace-avatar">
            <Workflow size={16} />
          </div>
          <div className="brand-text">
            <strong>Local workspace</strong>
            <span>ML Lablator v2</span>
          </div>
        </div>
      </aside>
      {mobile && (
        <button className="backdrop" onClick={() => setMobile(false)} aria-label="Close navigation" />
      )}
      <div className="main-shell">
        <header className="topbar">
          <div className="breadcrumb">
            <button
              className="icon-btn desktop-toggle"
              onClick={() => setCollapsed(!collapsed)}
              aria-label="Toggle sidebar"
            >
              <PanelLeftClose size={18} />
            </button>
            <button
              className="icon-btn mobile-toggle"
              onClick={() => setMobile(!mobile)}
              aria-label="Open navigation"
            >
              <Menu size={19} />
            </button>
            <span className="crumb-parent">Workspace</span>
            <ChevronRight size={13} />
            <strong>{title}</strong>
          </div>
          <div className="actions">
            <Badge
              status={health.data?.status === "ok" ? "completed" : health.error ? "failed" : "queued"}
            >
              {health.data?.status === "ok" ? "API online" : health.error ? "API offline" : "Connecting"}
            </Badge>
            <button className="icon-btn theme-toggle" onClick={toggleTheme} aria-label="Toggle theme">
              {theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
            </button>
          </div>
        </header>
        <main id="main-content">
          <div className="route-enter" key={page}>
            {process.env.NEXT_PUBLIC_LAB_PROFILE === "1" ? (
              <Profiler id={page} onRender={recordRender}>
                {content}
              </Profiler>
            ) : (
              content
            )}
          </div>
        </main>
      </div>
      {toast && (
        <div className="toast" role="status">
          <CircleCheck size={17} />
          {toast}
          <button className="icon-btn" onClick={() => setToast("")} aria-label="Dismiss notification">
            <X size={15} />
          </button>
        </div>
      )}
    </div>
  );
}

function Overview({ context }: { context: Context }) {
  const dashboard = useApi<Dashboard>("/overview", 2500);
  const data = dashboard.data;
  return (
    <div className="stack overview">
      <Heading
        title="Overview"
        subtitle="Monitor datasets, experiments and models across your workspace."
        actions={
          <>
            <Button onClick={() => context.go("datasets", "upload")}>
              <Upload size={15} /> Upload dataset
            </Button>
            <Button variant="primary" onClick={() => context.go("train")}>
              <Zap size={15} /> New experiment
            </Button>
          </>
        }
      />
      <section className="hero">
        <div className="hero-content">
          <div className="hero-kicker">
            <FlaskConical size={16} /> ML Lablator
          </div>
          <h2>
            Build. Experiment.
            <br />
            <span>Compare. Understand.</span>
          </h2>
          <p>
            Run a controlled ablation to measure how one modeling decision affects performance on the
            same samples.
          </p>
          <Button onClick={() => context.go("ablation")}>
            <GitBranch size={16} /> Open Ablation Lab <ArrowRight size={15} />
          </Button>
        </div>
        <div className="hero-art" aria-hidden="true">
          <div className="orb-ring ring-one" />
          <div className="orb-ring ring-two" />
          <div className="orb-ring ring-three" />
          <div className="orb-core">
            <FlaskConical size={48} strokeWidth={1.3} />
          </div>
          <i className="orb-dot dot-one" />
          <i className="orb-dot dot-two" />
          <i className="orb-dot dot-three" />
        </div>
      </section>
      <ErrorBox error={dashboard.error} />
      {data ? (
        <>
          <div className="stats-grid">
            {dashboardStats.map(([label, key, Icon, tint]) => (
              <div className="stat card" key={key}>
                <span className={`stat-icon ${tint}`}>
                  <Icon size={17} />
                </span>
                <span>{label}</span>
                <strong>{data[key].toLocaleString()}</strong>
              </div>
            ))}
          </div>
          <div className="overview-grid">
            <Card
              title="Workspace activity"
              note="Dataset imports and experiment submissions by day"
              action={
                <span className="activity-icon">
                  <Activity size={17} />
                </span>
              }
            >
              {data.activity.length ? (
                <Chart
                  height={225}
                  theme={context.theme}
                  data={[
                    {
                      type: "bar",
                      name: "Experiments",
                      x: data.activity.map((item) => item.date),
                      y: data.activity.map((item) => item.training),
                      marker: { color: colors[0] },
                    },
                    {
                      type: "bar",
                      name: "Datasets",
                      x: data.activity.map((item) => item.date),
                      y: data.activity.map((item) => item.datasets),
                      marker: { color: colors[1] },
                    },
                  ]}
                  layout={{
                    barmode: "group",
                    bargap: 0.62,
                    xaxis: { type: "category" },
                    yaxis: { dtick: 1 },
                  }}
                />
              ) : (
                <Empty title="No activity yet">Import a dataset or start an experiment.</Empty>
              )}
            </Card>
            <Card
              title="Leading experiments"
              note="Best cross-validation run per evaluation group"
              action={
                <Button variant="quiet" onClick={() => context.go("experiments", "leaderboard")}>
                  <ArrowUpRight size={16} />
                </Button>
              }
            >
              {data.groups.length ? (
                <div className="card-body leaderboard-summary">
                  {data.groups.map((group, i) => (
                    <div className="sequence" key={i}>
                      <div className="inline">
                        <div className="stat-icon purple">
                          <FlaskConical size={14} />
                        </div>
                        <div>
                          <strong>{group.best}</strong>
                          <small>
                            {pretty(group.task)} · {group.runs} {group.runs === 1 ? "run" : "runs"}
                          </small>
                        </div>
                      </div>
                      <ChevronRight size={15} />
                    </div>
                  ))}
                </div>
              ) : (
                <Empty title="No ranked experiments yet" />
              )}
            </Card>
          </div>
          <Card
            title="Recent experiments"
            note="Latest runs across your workspace"
            action={
              <Button onClick={() => context.go("experiments")}>
                View all <ArrowRight size={15} />
              </Button>
            }
          >
            <RunTable runs={data.recent} open={context.openRun} />
          </Card>
        </>
      ) : (
        dashboard.isPending && <Pending />
      )}
    </div>
  );
}

function Settings({ theme, toggle }: { theme: string; toggle: () => void }) {
  const health = useApi<{ status: string; upload_mb: number; max_rows: number; workers: number }>(
    "/health",
  );
  const system = useApi<{
    enabled: boolean;
    cpu_percent: number;
    ram_used_mib: number;
    available_mib: number;
    storage_mib: number;
    workers: number;
    threads_per_job: number;
    queues: Record<string, number>;
    gpus: string[];
    training: number[];
    cache: { hits: number; misses: number; bytes: number };
    api: { p95_ms?: number };
    inference: { p95_ms?: number };
  }>("/system", 10000);
  return (
    <div className="stack">
      <Heading
        title="Settings"
        subtitle="Manage appearance and inspect the limits of this local workspace."
      />
      <div className="fields two">
        <Card title="Appearance">
          <div className="card-body actions">
            <Badge>{pretty(theme)} theme</Badge>
            <Button onClick={toggle}>Switch theme</Button>
          </div>
        </Card>
        <Card title="Runtime limits">
          <div className="card-body stack">
            <ErrorBox error={health.error} />
            {health.data && (
              <Metrics
                values={{
                  upload_limit_mb: health.data.upload_mb,
                  max_rows: health.data.max_rows,
                  worker_concurrency: health.data.workers,
                }}
              />
            )}
            <LinkButton href="http://localhost:8000/docs">Open API reference</LinkButton>
          </div>
        </Card>
      </div>
      {system.data?.enabled && (
        <Card title="System monitoring">
          <div className="card-body stack">
            <Metrics
              values={{
                cpu_percent: system.data.cpu_percent,
                ram_used_mib: system.data.ram_used_mib,
                workspace_available_mib: system.data.available_mib,
                storage_mib: system.data.storage_mib,
                active_jobs: system.data.queues.running ?? 0,
                queued_jobs: system.data.queues.queued ?? 0,
                threads_per_job: system.data.threads_per_job,
                workers: system.data.workers,
                api_p95_ms: system.data.api.p95_ms ?? null,
                inference_p95_ms: system.data.inference.p95_ms ?? null,
                last_training_seconds: system.data.training[0] ?? null,
                cache_hits: system.data.cache.hits,
                cache_misses: system.data.cache.misses,
                cache_mib: system.data.cache.bytes / 1024 ** 2,
              }}
            />
            {system.data.gpus.length > 0 && (
              <p>GPU index, utilization %, used MiB, total MiB: {system.data.gpus.join(" | ")}</p>
            )}
          </div>
        </Card>
      )}
    </div>
  );
}
