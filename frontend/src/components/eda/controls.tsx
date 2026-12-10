"use client";
import { Plus, Trash2 } from "lucide-react";
import { Button, Field, Select, display, pretty } from "../common";
import { eligible, methods, type Column, type Filter, type Item, type Spec } from "./types";

export function Filters({
  value,
  columns,
  change,
  label = "Dataset filters",
}: {
  value: Filter[];
  columns: Column[];
  change: (next: Filter[]) => void;
  label?: string;
}) {
  function patch(index: number, next: Partial<Filter>) {
    change(value.map((item, i) => (i === index ? { ...item, ...next } : item)));
  }
  return (
    <details className="eda-filters">
      <summary>
        {label} <span>{value.length ? `${value.length} active` : "All rows"}</span>
      </summary>
      <div className="stack">
        {value.map((filter, i) =>
          filter.operator === "in_ids" ? (
            <div className="eda-row-line" key={i}>
              <span>{filter.value.split(",").length} selected source rows</span>
              <Button onClick={() => change(value.filter((_, j) => j !== i))}>
                Remove selection filter
              </Button>
            </div>
          ) : (
            <div className="eda-filter-row" key={i}>
              <Field title={`Filter ${i + 1} column`}>
                <Select
                  value={filter.column}
                  options={columns.map((c) => [c.name, c.name])}
                  onChange={(column) => patch(i, { column })}
                />
              </Field>
              <Field title="Condition">
                <Select
                  value={filter.operator}
                  onChange={(operator) => patch(i, { operator })}
                  options={[
                    ["eq", "Equals"],
                    ["ne", "Does not equal"],
                    ["contains", "Contains"],
                    ["gt", "Greater than"],
                    ["ge", "At least"],
                    ["lt", "Less than"],
                    ["le", "At most"],
                    ["missing", "Is missing"],
                    ["present", "Is present"],
                  ]}
                />
              </Field>
              {!["missing", "present"].includes(filter.operator) && (
                <Field title="Value">
                  <input
                    value={filter.value}
                    placeholder="Enter value"
                    onChange={(event) => patch(i, { value: event.target.value })}
                  />
                </Field>
              )}
              <Button
                aria-label={`Remove filter ${i + 1}`}
                onClick={() => change(value.filter((_, j) => i !== j))}
              >
                <Trash2 size={15} />
              </Button>
            </div>
          ),
        )}
        <div>
          <Button
            disabled={!columns.length || value.length >= 12}
            onClick={() =>
              change([...value, { column: columns[0].name, operator: "contains", value: "" }])
            }
          >
            <Plus size={14} /> Add filter
          </Button>
        </div>
      </div>
    </details>
  );
}

export function Configuration({
  item,
  draft,
  columns,
  change,
}: {
  item: Item;
  draft: Spec;
  columns: Column[];
  change: (spec: Spec) => void;
}) {
  const typed = (key: string, value: string) => {
    const next = { ...draft.columns };
    if (value) next[key] = value;
    else delete next[key];
    change({ ...draft, columns: next });
  };
  const featureType =
    item.family === "association"
      ? draft.method === "cramers" && item.id !== "vif"
        ? "cat"
        : ["point_biserial", "eta", "mutual_information"].includes(draft.method ?? "") &&
            item.id !== "vif"
          ? "any"
          : "num"
      : item.feature_type;
  const showFeatures =
    item.minimum_features > 0 ||
    ["numeric", "quality", "target", "hypothesis", "anomaly"].includes(item.family);
  const numberOptions: Record<string, [string, number, number, number, number]> = {
    bins: ["Histogram bins", 28, 5, 100, 1],
    period: ["Window / period", 14, 2, 252, 1],
    lag: ["Lag", 1, 1, 120, 1],
    annual_periods: ["Periods per year", 252, 1, 100000, 1],
    deviation: ["Band deviation", 2, 0.1, 10, 0.1],
    threshold: ["Threshold", item.family === "association" ? 0.7 : 1.5, 0.01, 20, 0.01],
    contamination: ["Expected flag fraction", 0.05, 0.001, 0.35, 0.001],
    alpha: ["Significance level", 0.05, 0.001, 0.49, 0.001],
  };
  const controls = item.options.filter((key) => key in numberOptions);
  return (
    <div className="stack">
      <div className="eda-field-grid">
        {Object.entries({ ...item.required, ...item.optional }).map(([role, type]) => (
          <Field
            key={role}
            title={`${({ x: "X axis", y: "Y axis", z: "Z axis", color: "Group / color", time: "Timestamp" } as Record<string, string>)[role] ?? pretty(role)}${role in item.required ? " *" : ""}`}
          >
            <Select
              value={draft.columns[role] ?? ""}
              options={columns
                .filter(
                  (c) =>
                    eligible(c, type) || (type === "time" && !!draft.date_format && c.kind === "cat"),
                )
                .map((c) => [c.name, c.name])}
              placeholder={role in item.required ? "Choose column" : "None"}
              onChange={(value) => typed(role, value)}
            />
          </Field>
        ))}
        {item.options.includes("method") && item.id !== "vif" && item.id !== "statistics" && (
          <Field title="Method">
            <Select
              value={draft.method ?? ""}
              placeholder="Automatic"
              options={methods[item.family] ?? []}
              onChange={(method) =>
                change({
                  ...draft,
                  method,
                  features:
                    item.family === "association"
                      ? columns
                          .filter((col) =>
                            eligible(
                              col,
                              method === "cramers"
                                ? "cat"
                                : ["point_biserial", "eta", "mutual_information"].includes(method)
                                  ? "any"
                                  : "num",
                            ),
                          )
                          .slice(0, 4)
                          .map((col) => col.name)
                      : draft.features,
                })
              }
            />
          </Field>
        )}
        {item.options.includes("aggregation") && (
          <Field title="Aggregation">
            <Select
              value={draft.aggregation ?? "count"}
              onChange={(aggregation) => change({ ...draft, aggregation })}
              options={[
                ["count", "Count / default"],
                "sum",
                "mean",
                "median",
                "min",
                "max",
                "first",
                "last",
              ]}
            />
          </Field>
        )}
        {item.options.includes("sort") && (
          <Field title="Category order">
            <Select
              value={draft.sort ?? "value_desc"}
              onChange={(sort) => change({ ...draft, sort })}
              options={[
                ["value_desc", "Largest first"],
                ["value_asc", "Smallest first"],
                ["label_asc", "A to Z"],
              ]}
            />
          </Field>
        )}
        {item.options.includes("normalization") &&
          ["bar", "horizontal_bar", "count", "grouped_bar", "stacked_bar", "cloud_price_mix"].includes(
            item.id,
          ) && (
            <Field title="Normalization">
              <Select
                value={draft.normalization ?? "none"}
                onChange={(normalization) => change({ ...draft, normalization })}
                options={[
                  ["none", "Absolute values"],
                  ["percent", "Percent of aggregate total"],
                ]}
              />
            </Field>
          )}
        {"time" in item.required && (
          <Field title="Timestamp format">
            <input
              placeholder="Automatic · or %d/%m/%Y"
              maxLength={80}
              value={draft.date_format ?? ""}
              onChange={(event) => change({ ...draft, date_format: event.target.value })}
            />
          </Field>
        )}
        {item.options.includes("frequency") && (
          <Field title="Time frequency">
            <Select
              value={draft.frequency ?? "native"}
              onChange={(frequency) => change({ ...draft, frequency })}
              options={[
                ["native", "Observed timestamps"],
                ["h", "Hourly"],
                ["D", "Daily"],
                ["W", "Weekly"],
                ["MS", "Monthly"],
                ["QS", "Quarterly"],
                ["YS", "Yearly"],
              ]}
            />
          </Field>
        )}
        {controls.map((key) => {
          const [label, fallback, min, max, step] = numberOptions[key];
          const value = draft[key as keyof Spec];
          return (
            <Field key={key} title={label}>
              <input
                type="number"
                min={min}
                max={max}
                step={step}
                value={typeof value === "number" ? value : fallback}
                onChange={(event) =>
                  change({
                    ...draft,
                    [key]: event.target.value === "" ? undefined : Number(event.target.value),
                  })
                }
              />
            </Field>
          );
        })}
      </div>
      {showFeatures && (
        <details className="eda-filters" open={item.minimum_features > 0}>
          <summary>
            Feature columns <span>{draft.features.length} selected</span>
          </summary>
          <div className="eda-checks">
            {columns
              .filter((c) => eligible(c, featureType))
              .map((c) => (
                <label key={c.name} className="check">
                  <input
                    type="checkbox"
                    checked={draft.features.includes(c.name)}
                    onChange={(event) =>
                      change({
                        ...draft,
                        features: event.target.checked
                          ? [...draft.features, c.name].slice(0, 18)
                          : draft.features.filter((name) => name !== c.name),
                      })
                    }
                  />
                  {c.name}
                </label>
              ))}
          </div>
        </details>
      )}
      <Filters
        label="Chart filters"
        value={draft.filters}
        columns={columns}
        change={(filters) => change({ ...draft, filters })}
      />
      <details className="eda-filters">
        <summary>Appearance and axes</summary>
        <div className="eda-field-grid">
          <Field title="Chart title">
            <input
              placeholder={item.name}
              value={draft.title ?? ""}
              onChange={(e) => change({ ...draft, title: e.target.value })}
            />
          </Field>
          <Field title="X label">
            <input
              value={draft.xlabel ?? ""}
              onChange={(e) => change({ ...draft, xlabel: e.target.value })}
            />
          </Field>
          <Field title="Y label">
            <input
              value={draft.ylabel ?? ""}
              onChange={(e) => change({ ...draft, ylabel: e.target.value })}
            />
          </Field>
          <Field title="Palette">
            <Select
              value={draft.palette ?? "studio"}
              onChange={(palette) => change({ ...draft, palette })}
              options={["studio", "ocean", "ember"]}
            />
          </Field>
          <Field title="Legend">
            <Select
              value={draft.legend ?? "bottom"}
              onChange={(legend) => change({ ...draft, legend })}
              options={["bottom", "right", "hide"]}
            />
          </Field>
          <div className="stack eda-toggles">
            {(["log_x", "log_y", ...(item.options.includes("trend") ? ["trend"] : [])] as const).map(
              (key) => (
                <label key={key} className="check">
                  <input
                    type="checkbox"
                    checked={Boolean(draft[key as keyof Spec])}
                    onChange={(event) => change({ ...draft, [key]: event.target.checked })}
                  />
                  {pretty(key)}
                </label>
              ),
            )}
          </div>
        </div>
      </details>
    </div>
  );
}

export function ColumnCard({ column }: { column: Column }) {
  return (
    <div className="stack">
      <dl className="eda-stat-list">
        {Object.entries({
          Storage: column.dtype,
          Missing: column.missing,
          Distinct: column.unique,
          Infinite: column.infinite,
          "IQR flags": column.outliers,
          ...(column.inferred_frequency ? { Frequency: column.inferred_frequency } : {}),
          ...(column.date_start
            ? {
                Earliest: column.date_start,
                Latest: column.date_end,
                "Duplicate timestamps": column.time_duplicates,
              }
            : {}),
        }).map(([key, value]) => (
          <div key={key}>
            <dt>{key}</dt>
            <dd>{display(value)}</dd>
          </div>
        ))}
        {column.statistics &&
          Object.entries(column.statistics).map(([key, value]) => (
            <div key={key}>
              <dt>{pretty(key)}</dt>
              <dd>{display(value)}</dd>
            </div>
          ))}
      </dl>
      {column.levels?.length ? (
        <div className="stack">
          {column.levels.map((level) => (
            <div className="eda-row-line" key={level.value}>
              <span>{level.value}</span>
              <strong>{display(level.count)}</strong>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}
