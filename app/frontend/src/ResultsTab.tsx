import { useEffect, useMemo, useState } from "react";
import { api, fmtF1, fmtTime, fmtUsd, runKind, type Options, type RunSummary } from "./api";
import CostF1Chart, { toBaselines, toPoints } from "./CostF1Chart";
import RunDetailPanel from "./RunDetail";

/** The context only matters when a planner reads it; a fixed-plan run may still build
 *  one (the node is on by default), but nothing consumes it. */
function contextCell(r: RunSummary): string {
  if (!r.nodes.includes("planner")) return "n/a (no planner)";
  if (!r.nodes.includes("context")) return "none";
  return `${(r.context_sections ?? []).join("+")}${r.context_format ? `, ${r.context_format}` : ""}`;
}

export default function ResultsTab({ options, version, openRunId, onOpenRun }: {
  options: Options;
  version: number;
  openRunId: string | null;
  onOpenRun: (id: string | null) => void;
}) {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState<"all" | "ok" | "failed">("all");
  const [cleanOnly, setCleanOnly] = useState(false);
  const [evaluator, setEvaluator] = useState(options.evaluators[0]?.name ?? "rf");
  const [perLabel, setPerLabel] = useState(true);

  const load = () => api.runs().then((r) => (setRuns(r), setError(null))).catch((e: Error) => setError(e.message));
  useEffect(() => void load(), [version]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return runs.filter((r) =>
      (status === "all" || r.status === status) &&
      (!cleanOnly || r.git_dirty === false) &&
      (!q || [r.label, r.run_id, r.role, runKind(r), r.context_format].some((s) => s?.toLowerCase().includes(q))),
    );
  }, [runs, query, status, cleanOnly]);
  const points = useMemo(() => toPoints(filtered, evaluator, perLabel), [filtered, evaluator, perLabel]);
  const baselines = useMemo(() => toBaselines(filtered, evaluator), [filtered, evaluator]);

  return (
    <div className="results">
      <div className="filters">
        <input type="search" placeholder="Filter: label, run id, role, model, plan, format" value={query} onChange={(e) => setQuery(e.target.value)} />
        <select value={status} onChange={(e) => setStatus(e.target.value as typeof status)} aria-label="Status">
          <option value="all">all statuses</option>
          <option value="ok">ok</option>
          <option value="failed">failed</option>
        </select>
        <label className="check">
          <input type="checkbox" checked={cleanOnly} onChange={(e) => setCleanOnly(e.target.checked)} />
          measurements only (clean tree)
        </label>
        <select value={evaluator} onChange={(e) => setEvaluator(e.target.value)} aria-label="Evaluator for the chart">
          {options.evaluators.map((ev) => <option key={ev.name} value={ev.name}>F1: {ev.name}</option>)}
        </select>
        <div className="segmented" role="group" aria-label="Chart granularity">
          <button className={perLabel ? "active" : ""} onClick={() => setPerLabel(true)}>per label (mean)</button>
          <button className={!perLabel ? "active" : ""} onClick={() => setPerLabel(false)}>per run</button>
        </div>
        <button className="link" onClick={load}>refresh</button>
      </div>
      {error && <div className="banner error">{error}</div>}

      <div className="card">
        <h2>Cost vs quality</h2>
        <CostF1Chart points={points} baselines={baselines} evaluator={evaluator} perLabel={perLabel} onPick={onOpenRun} />
      </div>

      <div className="card table-card">
        <h2>Runs <span className="muted">({filtered.length} of {runs.length})</span></h2>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>started</th><th>label</th><th>role</th><th>plan from</th><th>context</th>
                {options.evaluators.map((ev) => <th key={ev.name} className="num">F1 {ev.name}</th>)}
                <th className="num">tokens in / out</th><th className="num">cost</th><th className="num">steps</th>
                <th>tree</th><th>status</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((r) => (
                <tr key={r.run_id} className={openRunId === r.run_id ? "selected" : ""} onClick={() => onOpenRun(r.run_id)} tabIndex={0}
                  onKeyDown={(e) => e.key === "Enter" && onOpenRun(r.run_id)}>
                  <td className="nowrap">{fmtTime(r.started_at)}</td>
                  <td>{r.label ?? <span className="muted">–</span>}</td>
                  <td><span className={`role ${r.role}`}>{r.role}</span></td>
                  <td>{runKind(r)}</td>
                  <td className="muted">{contextCell(r)}</td>
                  {options.evaluators.map((ev) => {
                    const s = r.scores[ev.name];
                    return (
                      <td key={ev.name} className="num">
                        {fmtF1(s?.f1)}
                        {s?.converged === false && <span className="flag" title="logreg did not converge">not conv.</span>}
                      </td>
                    );
                  })}
                  <td className="num nowrap">{r.totals.input_tokens ? `${r.totals.input_tokens.toLocaleString()} / ${r.totals.output_tokens?.toLocaleString()}` : "–"}</td>
                  <td className="num">{fmtUsd(r.totals.cost_usd)}</td>
                  <td className="num">{r.plan_n_steps || "–"}</td>
                  <td>{r.git_dirty === false ? "clean" : r.git_dirty ? <span className="flag">dirty</span> : "?"}</td>
                  <td><span className={`status ${r.status}`}>{r.status}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {openRunId && <RunDetailPanel runId={openRunId} onClose={() => onOpenRun(null)} />}
    </div>
  );
}
