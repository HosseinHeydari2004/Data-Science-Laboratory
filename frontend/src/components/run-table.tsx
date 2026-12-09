"use client";
import { ArrowUpRight, FlaskConical } from "lucide-react";
import { Badge, Button, Empty, pretty, shortDate } from "./common";
import type { Run } from "./types";
export function RunTable({
  runs,
  open,
  onCompare,
}: {
  runs: Run[];
  open: (id: string) => void;
  onCompare?: (id: string) => void;
}) {
  if (!runs.length) return <Empty title="No experiments found" />;
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Experiment</th>
            <th>Estimator</th>
            <th>Task</th>
            <th>Status</th>
            <th>Created</th>
            {onCompare && <th>Compare</th>}
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <tr key={run.id}>
              <td>
                <button className="text-button run-name" onClick={() => open(run.id)}>
                  <FlaskConical size={14} />
                  {run.name}
                  <ArrowUpRight size={12} />
                </button>
              </td>
              <td>{run.config.algorithm}</td>
              <td className="muted">{pretty(run.config.task)}</td>
              <td>
                <Badge status={run.status}>{pretty(run.status)}</Badge>
              </td>
              <td className="muted">{shortDate(run.created)}</td>
              {onCompare && (
                <td>
                  <Button
                    variant="quiet"
                    disabled={run.status !== "completed"}
                    onClick={() => onCompare(run.id)}
                  >
                    Select
                  </Button>
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
