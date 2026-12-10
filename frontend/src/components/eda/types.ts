import type { Row } from "../types";

export type Filter = { column: string; operator: string; value: string };
export type Item = {
  id: string;
  name: string;
  category: string;
  description: string;
  family: string;
  required: Record<string, string>;
  optional: Record<string, string>;
  options: string[];
  minimum_features: number;
  feature_type: string;
};
export type Column = {
  name: string;
  kind: string;
  dtype: string;
  missing: number;
  unique: number;
  infinite: number;
  outliers: number;
  constant: boolean;
  high_cardinality: boolean;
  possible_identifier: boolean;
  statistics?: Record<string, number | null>;
  levels?: { value: string; count: number }[];
  date_start?: string;
  date_end?: string;
  inferred_frequency?: string;
  invalid_time?: number;
  time_duplicates?: number;
};
export type Suggestion = {
  chart: string;
  columns: Record<string, string>;
  features: string[];
  reason: string;
};
export type Profile = {
  rows: number;
  column_count: number;
  memory_bytes: number;
  missing: number;
  duplicates: number;
  infinite: number;
  outliers: number;
  types: Record<string, number>;
  constants: number;
  identifiers: number;
  high_cardinality: number;
  columns: Column[];
  insights: string[];
  recommendations: Suggestion[];
};
export type Figure = {
  title: string;
  version: string;
  data: object[];
  layout: Record<string, unknown>;
  filtered_rows: number;
  chart_records: number;
  notes: string[];
  sample?: { shown: number; total: number; method: string } | null;
};
export type Spec = {
  chart: string;
  columns: Record<string, string>;
  features: string[];
  filters: Filter[];
  target: string;
  bins?: number;
  period?: number;
  lag?: number;
  annual_periods?: number;
  deviation?: number;
  contamination?: number;
  threshold?: number;
  alpha?: number;
  frequency?: string;
  date_format?: string;
  aggregation?: string;
  normalization?: string;
  sort?: string;
  method?: string;
  title?: string;
  xlabel?: string;
  ylabel?: string;
  log_x?: boolean;
  log_y?: boolean;
  trend?: boolean;
  legend?: string;
  palette?: string;
};
export type Slot = { key: string; config: Spec; width: "half" | "full"; height: number };
export type Board = {
  id?: string;
  name: string;
  version: string;
  target: string;
  filters: Filter[];
  charts: Slot[];
};
export type Rows = { items: Row[]; total: number };

export const eligible = (column: Column, role: string) =>
  role === "any" || column.kind === role || (role === "cat" && column.kind === "bool");

export function initialSpec(item: Item, columns: Column[], suggestion?: Suggestion): Spec {
  const mapped: Record<string, string> = {};
  const label = (name: string) => name.toLowerCase().replace(/[^a-z0-9]/g, "");
  const seen = new Set<string>();
  const aliases: Record<string, string[]> = {
    y:
      item.category === "Price & Finance"
        ? ["price", "close", "adjustedclose", "rate", "retailprice", "unitprice"]
        : [],
    open: ["open"],
    close: ["close", "adjustedclose"],
    high: ["high"],
    low: ["low"],
    volume: ["volume", "vol"],
    lower: ["lower", "lowerbound"],
    upper: ["upper", "upperbound"],
    color: ["asset", "symbol", "provider", "region"],
  };
  for (const [role, type] of Object.entries(item.required)) {
    const options = columns.filter((column) => eligible(column, type));
    const exact = options.find((column) => aliases[role]?.includes(label(column.name)));
    const selected = exact ?? options.find((column) => !seen.has(column.name)) ?? options[0];
    if (selected) {
      mapped[role] = selected.name;
      seen.add(selected.name);
    }
  }
  const features = item.minimum_features
    ? columns
        .filter((col) => eligible(col, item.feature_type))
        .slice(0, 4)
        .map((col) => col.name)
    : [];
  return {
    chart: item.id,
    columns: suggestion?.columns ?? mapped,
    features: suggestion?.features ?? features,
    target: "",
    filters: [],
    ...(item.id === "macd" || item.id === "ichimoku" ? { period: 26 } : {}),
    ...(item.id === "cloud_price_mix" ? { aggregation: "median" } : {}),
    ...(item.category === "Correlation" ? { threshold: 0.7 } : {}),
    ...(item.id === "calendar" || item.id === "calendar_performance" ? { frequency: "D" } : {}),
  };
}

export const withScope = (spec: Spec, board: Pick<Board, "filters" | "target">): Spec => ({
  ...spec,
  target: board.target || spec.target,
  filters: [
    ...new Map(
      [...spec.filters, ...board.filters].map((filter) => [JSON.stringify(filter), filter]),
    ).values(),
  ],
});

export const methods: Record<string, [string, string][]> = {
  association: [
    ["pearson", "Pearson"],
    ["spearman", "Spearman"],
    ["kendall", "Kendall"],
    ["cramers", "Cramér’s V"],
    ["mutual_information", "Mutual information"],
    ["point_biserial", "Point-biserial"],
    ["eta", "Correlation ratio"],
  ],
  anomaly: [
    ["iqr", "Interquartile range"],
    ["zscore", "Z-score"],
    ["modified_zscore", "Modified Z-score"],
    ["isolation_forest", "Isolation Forest"],
    ["lof", "Local Outlier Factor"],
    ["mahalanobis", "Mahalanobis"],
  ],
  hypothesis: [
    ["shapiro", "Shapiro–Wilk"],
    ["anderson", "Anderson–Darling"],
    ["dagostino", "D’Agostino"],
    ["welch_t", "Independent Welch t-test"],
    ["paired_t", "Paired t-test"],
    ["anova", "One-way ANOVA"],
    ["mann_whitney", "Mann–Whitney U"],
    ["kruskal", "Kruskal–Wallis"],
    ["chi_square", "Chi-square"],
    ["levene", "Levene"],
    ["ks", "Kolmogorov–Smirnov"],
  ],
};
