export type Scalar = string | number | boolean | null;
export type Row = Record<string, Scalar>;
export type Column = { name: string; dtype: string; missing: number; unique: number };
export type Version = {
  id: string;
  dataset_id: string;
  created: string;
  rows: number;
  columns: Column[];
  missing: number;
  fingerprint: string;
  parent: string | null;
  operations: Operation[];
  before?: { rows: number; columns: Column[]; missing: number };
};
export type Dataset = {
  id: string;
  name: string;
  current: string;
  created: string;
  rows: number;
  columns: Column[];
  missing: number;
};
export type Operation = {
  kind: string;
  column?: string;
  value?: unknown;
  match?: unknown;
  operator?: string;
};
export type Config = {
  name: string;
  version: string;
  task: string;
  target: string | null;
  features: string[];
  categorical: string[];
  algorithm: string;
  params: Record<string, Scalar>;
  preprocessing: Record<string, string>;
  validation: string;
  test_size: number;
  folds: number;
  seed: number;
  group: string | null;
  time: string | null;
  reduction: string;
  dimensions: number;
};
export type Factor = { name: string; parameter: string | null; before: unknown; after: unknown };
export type Feature = { kind: string; options: string[] };
export type Run = {
  id: string;
  name: string;
  status: string;
  created: string;
  config: Config;
  metrics?: Record<string, number | null>;
  folds?: Record<string, number | null>[];
  cross_validation?: Record<string, { mean: number; std: number }>;
  duration?: number;
  baseline?: string;
  factor?: Factor;
  job: string;
  tags: string[];
  notes: string;
  error?: string;
  labels?: Scalar[];
  classes?: Scalar[];
  confusion?: number[][];
  curves?: { label: Scalar; fpr: number[]; tpr: number[]; precision: number[]; recall: number[] }[];
  report?: Record<string, unknown>;
  feature_schema?: Record<string, Feature>;
  warning?: string;
  explained_variance?: number[];
  components?: number[][];
};
export type Job = {
  id: string;
  name: string;
  status: string;
  logs: string[];
  progress: [number, number];
  error?: string;
  started?: string;
  finished?: string;
};
export type JobResult<T> = Job & { result?: T };
export type Model = {
  id: string;
  name: string;
  status: string;
  created: string;
  experiment: string;
  algorithm: string;
  version_number: number;
  dataset_version: string;
  schema: Record<string, Feature>;
  metrics: Record<string, number>;
  labels: Scalar[];
  tags: string[];
  notes: string;
};
export type Page<T> = { items: T[]; total: number };
export type Parameter = {
  type: "choice" | "number" | "integer";
  default: Scalar;
  min?: number;
  max?: number;
  choices?: string[];
  description: string;
};
export type Catalog = {
  algorithms: string[];
  preprocessing: Record<string, string[]>;
  defaults: Record<string, string>;
};
export type Comparison = {
  experiments: Run[];
  comparisons: {
    id: string;
    compatible: boolean;
    configuration: Record<string, [unknown, unknown]>;
    duration_difference: number;
    fold_deltas: Record<string, (number | null)[]>;
    metrics: Record<
      string,
      {
        baseline: number;
        variant: number;
        absolute: number;
        relative_percent: number | null;
        improved: boolean | null;
      }
    >;
  }[];
};
