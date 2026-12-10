"use client";
import { useEffect, useMemo, useRef, useState, type ReactNode, type ButtonHTMLAttributes } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { useQuery } from "@tanstack/react-query";
import { createColumnHelper, flexRender, getCoreRowModel, useReactTable } from "@tanstack/react-table";
import { ArrowDown, ArrowUp, ChevronDown, CircleAlert, Inbox, LoaderCircle } from "lucide-react";
import { cva } from "class-variance-authority";
import type { Job, Row, Scalar } from "./types";

export const API = "/api/v1";
export async function request<T>(
  path: string,
  method = "GET",
  data?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(API + path, {
    method,
    signal,
    headers: data && !(data instanceof FormData) ? { "Content-Type": "application/json" } : undefined,
    body: data instanceof FormData ? data : data !== undefined ? JSON.stringify(data) : undefined,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => undefined);
    const detail = body?.detail;
    throw new Error(
      Array.isArray(detail)
        ? detail.map((entry: { msg: string }) => entry.msg).join(". ")
        : (detail ?? `Request failed (${response.status})`),
    );
  }
  return response.status === 204 ? (undefined as T) : response.json();
}
export function useApi<T>(path: string | null, interval?: number) {
  return useQuery({
    queryKey: [path],
    queryFn: ({ signal }) => request<T>(path!, "GET", undefined, signal),
    enabled: !!path,
    staleTime: path?.startsWith("/versions/") || path?.startsWith("/parameters") ? 300_000 : 1000,
    refetchInterval: (query) => {
      const result = query.state.data as { status?: string; enabled?: boolean } | undefined;
      if (
        result?.enabled === false ||
        (path?.startsWith("/jobs/") &&
          ["completed", "failed", "cancelled"].includes(result?.status ?? "")) ||
        (path?.startsWith("/experiments/") &&
          ["completed", "failed", "cancelled"].includes(result?.status ?? ""))
      )
        return false;
      return interval;
    },
  });
}
export function useDebounced(value: string) {
  const [delayed, setDelayed] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setDelayed(value), 250);
    return () => window.clearTimeout(timer);
  }, [value]);
  return delayed;
}
export function uploadForm(file: File) {
  const result = new FormData();
  result.append("file", file);
  return result;
}
export function uploadWithProgress<T>(path: string, file: File, progress: (value: number) => void) {
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", API + path);
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) progress(Math.round((100 * event.loaded) / event.total));
    };
    xhr.onload = () =>
      xhr.status < 300
        ? resolve(xhr.response)
        : reject(new Error(xhr.response?.detail ?? "Upload failed"));
    xhr.onerror = () => reject(new Error("Upload connection failed"));
    xhr.send(uploadForm(file));
  });
}
export function pretty(value: string) {
  return value.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
}
export function display(value: unknown): string {
  if (value === undefined || value === null) return "—";
  if (typeof value === "number") return value.toLocaleString("en-US", { maximumFractionDigits: 4 });
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}
export function shortDate(value: string) {
  return new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  }).format(new Date(value));
}
const buttonStyle = cva("button", {
  variants: { variant: { primary: "button-primary", secondary: "", quiet: "button-quiet" } },
  defaultVariants: { variant: "secondary" },
});
export function Button({
  variant,
  className = "",
  type = "button",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "secondary" | "quiet" }) {
  return <button {...props} type={type} className={`${buttonStyle({ variant })} ${className}`} />;
}
export function LinkButton({
  href,
  children,
  download,
}: {
  href: string;
  children: ReactNode;
  download?: boolean;
}) {
  return (
    <a className="button" href={href} download={download}>
      {children}
    </a>
  );
}
export function Card({
  title,
  note,
  action,
  children,
  className = "",
}: {
  title?: ReactNode;
  note?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`card ${className}`}>
      {(title || action) && (
        <div className="card-head">
          <div>
            {title && <h2>{title}</h2>}
            {note && <p>{note}</p>}
          </div>
          {action}
        </div>
      )}
      {children}
    </section>
  );
}
export function Heading({
  title,
  subtitle,
  actions,
}: {
  title: string;
  subtitle: string;
  actions?: ReactNode;
}) {
  return (
    <div className="heading">
      <div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>
      {actions && <div className="actions">{actions}</div>}
    </div>
  );
}
export function Empty({
  title = "Nothing to display yet",
  children,
}: {
  title?: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <Inbox size={25} />
      <strong>{title}</strong>
      {children && <div>{children}</div>}
    </div>
  );
}
export function ErrorBox({ error }: { error: unknown }) {
  return error ? (
    <div role="alert" className="error">
      <CircleAlert size={16} />
      {error instanceof Error ? error.message : String(error)}
    </div>
  ) : null;
}
export function Pending() {
  return <div className="skeleton" role="status" aria-label="Loading" />;
}
export function Badge({ children, status }: { children: ReactNode; status?: string }) {
  return (
    <span className={`badge ${status ? "badge-" + status : ""}`}>
      {status && <i />}
      {children}
    </span>
  );
}
export function Field({ title, help, children }: { title: string; help?: string; children: ReactNode }) {
  return (
    <label className="field">
      <span>{title}</span>
      {children}
      {help && <small>{help}</small>}
    </label>
  );
}
export function Select({
  value,
  onChange,
  options,
  placeholder,
}: {
  value: string;
  onChange: (value: string) => void;
  options: (string | [string, string])[];
  placeholder?: string;
}) {
  return (
    <span className="select-wrap">
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {placeholder && <option value="">{placeholder}</option>}
        {options.map((option) => {
          const [key, label] = typeof option === "string" ? [option, pretty(option)] : option;
          return (
            <option key={key} value={key}>
              {label}
            </option>
          );
        })}
      </select>
      <ChevronDown size={14} />
    </span>
  );
}
export function Metrics({ values }: { values: Record<string, Scalar> }) {
  return (
    <div className="metrics">
      {Object.entries(values).map(([name, value]) => (
        <div key={name}>
          <span>{pretty(name)}</span>
          <strong>{display(value)}</strong>
        </div>
      ))}
    </div>
  );
}

const columnHelper = createColumnHelper<Row>();
const coreRows = getCoreRowModel<Row>();
export function DataTable({
  rows,
  columns,
  selected,
  sort,
  onSort,
  onSelect,
}: {
  rows: Row[];
  columns: string[];
  selected?: string;
  sort?: [string, boolean];
  onSort?: (column: string) => void;
  onSelect?: (column: string) => void;
}) {
  const definitions = useMemo(
    () =>
      columns.map((name) =>
        columnHelper.accessor((row) => row[name], {
          id: name,
          header: () => name,
          cell: (context) => display(context.getValue()),
        }),
      ),
    [columns],
  );
  // TanStack keeps an imperative table instance by design.
  // eslint-disable-next-line react-hooks/incompatible-library
  const table = useReactTable({ data: rows, columns: definitions, getCoreRowModel: coreRows });
  const viewport = useRef<HTMLDivElement>(null);
  const items = table.getRowModel().rows;
  const virtual = items.length >= 60;
  const virtualizer = useVirtualizer({
    count: items.length,
    getScrollElement: () => viewport.current,
    estimateSize: () => 40,
    enabled: virtual,
    overscan: 8,
    scrollMargin: 36,
  });
  const windowRows = virtualizer.getVirtualItems();
  const visible = virtual ? windowRows.map((item) => items[item.index]) : items;
  const before = windowRows.length ? Math.max(0, windowRows[0].start - 36) : 0;
  const after = windowRows.length
    ? Math.max(0, virtualizer.getTotalSize() - windowRows.at(-1)!.end + 36)
    : 0;
  return (
    <div ref={viewport} className={virtual ? "table-scroll virtual-table" : "table-scroll"}>
      <table>
        <thead>
          {table.getHeaderGroups().map((group) => (
            <tr key={group.id}>
              {group.headers.map((header) => (
                <th key={header.id} className={selected === header.id ? "selected-col" : ""}>
                  <div className="table-label">
                    {onSelect ? (
                      <button className="text-button" onClick={() => onSelect(header.id)}>
                        {header.id}
                      </button>
                    ) : (
                      flexRender(header.column.columnDef.header, header.getContext())
                    )}
                    {onSort && (
                      <button
                        className="icon-btn tiny"
                        title={`Sort by ${header.id}`}
                        aria-label={`Sort by ${header.id}`}
                        onClick={() => onSort(header.id)}
                      >
                        {sort?.[0] === header.id && !sort[1] ? (
                          <ArrowUp size={12} />
                        ) : (
                          <ArrowDown size={12} />
                        )}
                      </button>
                    )}
                  </div>
                </th>
              ))}
            </tr>
          ))}
        </thead>
        <tbody>
          {before > 0 && (
            <tr aria-hidden="true">
              <td colSpan={columns.length} style={{ height: before, padding: 0, border: 0 }} />
            </tr>
          )}
          {visible.map((row) => (
            <tr
              key={row.id}
              data-index={row.index}
              ref={virtual ? virtualizer.measureElement : undefined}
            >
              {row.getVisibleCells().map((cell) => (
                <td key={cell.id} className={selected === cell.column.id ? "selected-col" : ""}>
                  {flexRender(cell.column.columnDef.cell, cell.getContext())}
                </td>
              ))}
            </tr>
          ))}
          {after > 0 && (
            <tr aria-hidden="true">
              <td colSpan={columns.length} style={{ height: after, padding: 0, border: 0 }} />
            </tr>
          )}
        </tbody>
      </table>
      {!rows.length && <Empty title="No matching rows" />}
    </div>
  );
}
export function Pager({
  page,
  total,
  size,
  setPage,
}: {
  page: number;
  total: number;
  size: number;
  setPage: (page: number) => void;
}) {
  return (
    <div className="pager">
      <span>
        {total ? page * size + 1 : 0}–{Math.min((page + 1) * size, total)} of {total.toLocaleString()}{" "}
        rows
      </span>
      <div className="actions">
        <Button disabled={page === 0} onClick={() => setPage(page - 1)}>
          Previous
        </Button>
        <Button disabled={(page + 1) * size >= total} onClick={() => setPage(page + 1)}>
          Next
        </Button>
      </div>
    </div>
  );
}
export function JobPanel({ id, onUpdate }: { id: string; onUpdate: () => void }) {
  const starting = useApi<Job>(`/jobs/${id}`);
  const [event, setEvent] = useState<Job>();
  const [error, setError] = useState<unknown>();
  const job = event?.id === id ? event : starting.data;
  const active = job?.status === "queued" || job?.status === "running";
  useEffect(() => {
    if (!active) return;
    const source = new EventSource(API + `/jobs/${id}/events`);
    source.onmessage = (message) => {
      const next = JSON.parse(message.data) as Job;
      setEvent(next);
      if (["completed", "failed", "cancelled"].includes(next.status)) {
        source.close();
        onUpdate();
      }
    };
    return () => source.close();
  }, [id, active, onUpdate]);
  if (!job) return starting.error ? <ErrorBox error={starting.error} /> : <Pending />;
  const [done, total] = job.progress;
  return (
    <Card title="Execution" action={<Badge status={job.status}>{pretty(job.status)}</Badge>}>
      <div className="card-body stack">
        {active && (
          <div className="inline">
            <LoaderCircle className="spin" size={16} />
            <span>{job.logs.at(-1) ?? "Waiting for a worker"}</span>
          </div>
        )}
        {total > 0 && <progress max={total} value={done} aria-label="Job progress" />}
        {job.started && (
          <span className="muted">
            {job.finished
              ? `${display((Date.parse(job.finished) - Date.parse(job.started)) / 1000)} s elapsed`
              : `Started ${shortDate(job.started)}`}
          </span>
        )}
        <ErrorBox error={error ?? job.error} />
        {job.logs.length > 0 && <pre className="log">{job.logs.join("\n")}</pre>}
        {active && (
          <Button
            onClick={() =>
              request<Job>(`/jobs/${id}/cancel`, "POST")
                .then((value) => {
                  setEvent(value);
                  onUpdate();
                })
                .catch(setError)
            }
          >
            Cancel job
          </Button>
        )}
      </div>
    </Card>
  );
}
