"use client";
import { useEffect, useRef, useState, type RefObject } from "react";

type PickEvent = { points?: { customdata?: unknown; data?: { meta?: unknown } }[] };
type PlotElement = HTMLDivElement & {
  on?: (event: string, handler: (value: PickEvent) => void) => void;
  removeListener?: (event: string, handler: (value: PickEvent) => void) => void;
};
export type ChartTools = { download: (format: "png" | "svg") => Promise<void> };

type Plot = {
  downloadImage: (element: HTMLDivElement, options: object) => Promise<void>;
  react: (element: HTMLDivElement, data: object[], layout: object, config: object) => Promise<void>;
  purge: (element: HTMLDivElement) => void;
};
const libraries: Partial<Record<"basic" | "cartesian" | "full", Promise<Plot>>> = {};
const basicTypes = new Set(["bar", "scatter", "pie"]);
const cartesianTypes = new Set([...basicTypes, "histogram", "box", "heatmap"]);
function chartLibrary(data: object[]) {
  const traces = data.map((trace) => ("type" in trace ? String(trace.type) : "scatter"));
  if (traces.every((trace) => basicTypes.has(trace))) {
    return (libraries.basic ??= import("plotly.js-basic-dist-min").then(
      (module) => module.default as Plot,
    ));
  }
  if (traces.every((trace) => cartesianTypes.has(trace))) {
    return (libraries.cartesian ??= import("plotly.js-cartesian-dist-min").then(
      (module) => module.default as Plot,
    ));
  }
  return (libraries.full ??= import("plotly.js-dist-min").then((module) => module.default as Plot));
}
export const colors = ["#9b83fc", "#52d9b3", "#5aa7ff", "#ffae6c", "#e17da9", "#dce681"];
const axis = { automargin: true, zeroline: false };
export function Chart({
  data,
  layout,
  height = 265,
  theme = "dark",
  tools,
  onPick,
}: {
  data: object[];
  layout?: Record<string, unknown>;
  height?: number;
  theme?: string;
  tools?: RefObject<ChartTools | null>;
  onPick?: (ids: number[]) => void;
}) {
  const ref = useRef<PlotElement>(null);
  const selection = useRef(onPick);
  useEffect(() => {
    selection.current = onPick;
  }, [onPick]);
  const active = useRef<Plot>(null);
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setVisible(true);
          observer.disconnect();
        }
      },
      { rootMargin: "200px" },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const element = ref.current;
    if (!element || !visible) return;
    let mounted = true;
    const light = theme === "light";
    const gridcolor = light ? "#e5e8f0" : "#282838";
    const text = light ? "#555867" : "#9395ab";
    const { xaxis, yaxis, ...overrides } = layout ?? {};
    function select(event: PickEvent) {
      const ids = [
        ...new Set(
          (event.points ?? [])
            .filter(
              (point) => point.data?.meta === "source-rows" && typeof point.customdata === "number",
            )
            .map((point) => Number(point.customdata)),
        ),
      ].slice(0, 100);
      if (ids.length) selection.current?.(ids);
    }
    void chartLibrary(data).then(async (plotly) => {
      if (mounted) {
        if (active.current !== plotly) active.current?.purge(element);
        active.current = plotly;
        await plotly.react(
          element,
          data,
          {
            autosize: true,
            height,
            margin: { t: 15, l: 45, r: 16, b: 42 },
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            colorway: colors,
            font: { family: "system-ui, sans-serif", size: 11, color: text },
            hovermode: "closest",
            xaxis: { ...axis, gridcolor, ...(xaxis as object) },
            yaxis: { ...axis, gridcolor, ...(yaxis as object) },
            legend: { orientation: "h", y: -0.18 },
            ...overrides,
          },
          {
            responsive: true,
            displaylogo: false,
            displayModeBar: "hover",
            toImageButtonOptions: { format: "png", scale: 2 },
          },
        );
        if (!mounted) return;
        element.on?.("plotly_click", select);
        element.on?.("plotly_selected", select);
        if (tools)
          tools.current = {
            download: async (format) => {
              await plotly.downloadImage(element, {
                format,
                filename: "eda-chart",
                scale: format === "png" ? 2 : 1,
              });
            },
          };
      }
    });
    return () => {
      mounted = false;
      element.removeListener?.("plotly_click", select);
      element.removeListener?.("plotly_selected", select);
      if (tools) tools.current = null;
    };
  }, [data, layout, height, theme, visible, tools]);
  useEffect(() => {
    const element = ref.current;
    return () => {
      if (element) active.current?.purge(element);
    };
  }, []);
  return <div className="plot" ref={ref} style={{ minHeight: height }} />;
}
