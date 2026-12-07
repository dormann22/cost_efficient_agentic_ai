import { Fragment, useEffect, useMemo, useState } from "react";
import { api, fmtF1, fmtTime, fmtUsd, runKind, type Options, type RunSummary } from "./api";
import CostF1Chart, { groupKey, toBaselines, toPoints } from "./CostF1Chart";
import RunDetailPanel from "./RunDetail";

/** What the model was shown. Fixed-plan runs may build a context, but nothing reads it. */
function contextCell(r: RunSummary): string {
  if (r.role === "llm_baseline") return `raw rows only: ${r.context_sample_rows ?? "?"}`;
  if (!r.nodes.includes("planner")) return "n/a (no LLM)";
  if (!r.nodes.includes("context")) return "none";
  const sections = (r.context_sections ?? []).map((s) => (s === "samples" ? `${r.context_sample_rows ?? "?"} samples` : s));
  return `${sections.join(" + ")}${r.context_format ? ` (${r.context_format})` : ""}`;
}

const HIDDEN_KEY = "agentprep.results.hidden";
const CLEAN_KEY = "agentprep.results.cleanOnly";
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const std = (xs: number[]) => (xs.length > 1 ? Math.sqrt(xs.reduce((a, b) => a + (b - mean(xs)) ** 2, 0) / (xs.length - 1)) : 0);

/** One configuration = one label (+ role): the unit the thesis compares. */
interface Config {
  key: string;
  label: string;
  role: RunSummary["role"];
  runs: RunSummary[];
  ok: RunSummary[];
}

function toConfigs(runs: RunSummary[]): Config[] {
  const byKey = new Map<string, Config>();
  for (const r of runs) {
    const key = groupKey(r);
    const c = byKey.get(key) ?? { key, label: r.label ?? "(no label)", role: r.role, runs: [], ok: [] };
    c.runs.push(r);
    if (r.status === "ok") c.ok.push(r);
    byKey.set(key, c);
  }
  const order = { floor: 0, reference: 1, agent: 2, llm_baseline: 3, other: 4 };
  return [...byKey.values()].sort((a, b) => order[a.role] - order[b.role] || a.label.localeCompare(b.label));
}

function F1Cell({ runs, evaluator }: { runs: RunSummary[]; evaluator: string }) {
  const scores = runs.map((r) => r.scores[evaluator]).filter(Boolean);
  if (!scores.length) return <td className="num">–</td>;
  const f1s = scores.map((s) => s.f1);
  const notConverged = scores.filter((s) => s.converged === false).length;
  return (
    <td className="num nowrap">
      {fmtF1(mean(f1s))}
      {f1s.length > 1 && <span className="muted"> ± {fmtF1(std(f1s))}</span>}
      {notConverged > 0 && <span className="flag" title={`logreg did not converge in ${notConverged} run(s)`}>not conv.</span>}
    </td>
  );
}

/** Mean input tokens (with the cached share, which is billed at a fraction) and mean
 *  output tokens (incl. hidden reasoning tokens) per run. */
function TokenCells({ runs }: { runs: RunSummary[] }) {
  const inT = runs.map((r) => r.totals.input_tokens ?? 0);
  if (!inT.some(Boolean)) return <><td className="num">–</td><td className="num">–</td></>;
  const cached = mean(runs.map((r) => r.totals.cached_input_tokens ?? 0));
  const outT = mean(runs.map((r) => r.totals.output_tokens ?? 0));
  const reasoning = mean(runs.map((r) => r.totals.reasoning_tokens ?? 0));
  const n = (x: number) => Math.round(x).toLocaleString();
  return (
    <>
      <td className="num nowrap">{n(mean(inT))}{cached > 0 && <div className="muted small-text">{n(cached)} cached</div>}</td>
      <td className="num nowrap">{n(outT)}{reasoning > 0 && <div className="muted small-text">{n(reasoning)} reasoning</div>}</td>
    </>
  );
}

export default function ResultsTab({ options, version, openRunId, onOpenRun }: {
  options: Options;
  version: number;
  openRunId: string | null;
  onOpenRun: (id: string | null) => void;
}) {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [dataset, setDataset] = useState(options.defaults["data.active"] as string);
  const [currentModelsOnly, setCurrentModelsOnly] = useState(true);
  // On by default: measurements come from a clean tree, smoke runs from a dirty one.
  const [cleanOnly, setCleanOnly] = useState(() => localStorage.getItem(CLEAN_KEY) !== "false");
  useEffect(() => localStorage.setItem(CLEAN_KEY, String(cleanOnly)), [cleanOnly]);
  // Configurations switched off; kept in localStorage so a prepared view survives reloads.
  const [hidden, setHidden] = useState<Set<string>>(() => {
    try { return new Set(JSON.parse(localStorage.getItem(HIDDEN_KEY) ?? "[]") as string[]); } catch { return new Set(); }
  });
  useEffect(() => localStorage.setItem(HIDDEN_KEY, JSON.stringify([...hidden])), [hidden]);
  const [perLabel, setPerLabel] = useState(true);
  const [expanded, setExpanded] = useState<Set<string>>(new Set());

  const load = () => api.runs().then((r) => (setRuns(r), setError(null))).catch((e: Error) => setError(e.message));
  useEffect(() => void load(), [version]);

  const currentModels = useMemo(
    () => new Set([options.defaults["models.big.name"], options.defaults["models.small.name"]] as string[]),
    [options.defaults],
  );
  // Everything except the per-configuration switches: decides which chips exist.
  const scoped = useMemo(() => runs.filter((r) =>
    (r.dataset ?? dataset) === dataset &&
    (!cleanOnly || r.git_dirty === false) &&
    (!currentModelsOnly || !r.planner_model || currentModels.has(r.planner_model)),
  ), [runs, dataset, cleanOnly, currentModelsOnly, currentModels]);
  const allConfigs = useMemo(() => toConfigs(scoped), [scoped]);
  const visible = useMemo(() => scoped.filter((r) => !hidden.has(groupKey(r))), [scoped, hidden]);
  const configs = useMemo(() => allConfigs.filter((c) => !hidden.has(c.key)), [allConfigs, hidden]);
  const dsInfo = options.datasets.find((d) => d.name === dataset);
  const linePlans = (evaluator: string) =>
    dsInfo ? [dsInfo.floor_plan, dsInfo.reference_plans?.[evaluator]].filter((p): p is string => !!p) : [];
  const datasets = useMemo(
    () => [...new Set([dataset, ...options.datasets.map((d) => d.name), ...runs.map((r) => r.dataset).filter(Boolean)])],
    [runs, dataset, options.datasets],
  );

  const toggle = (set: Set<string>, key: string) => {
    const next = new Set(set);
    if (next.has(key)) next.delete(key); else next.add(key);
    return next;
  };

  return (
    <div className="results">
      <div className="filters">
        <select value={dataset} onChange={(e) => setDataset(e.target.value)} aria-label="Dataset">
          {datasets.map((d) => <option key={d} value={d}>dataset: {d}</option>)}
        </select>
        <label className="check" title={`Hide LLM runs made with other models than ${[...currentModels].join(" / ")}`}>
          <input type="checkbox" checked={currentModelsOnly} onChange={(e) => setCurrentModelsOnly(e.target.checked)} />
          current models only
        </label>
        <label className="check">
          <input type="checkbox" checked={cleanOnly} onChange={(e) => setCleanOnly(e.target.checked)} />
          measurements only (clean tree)
        </label>
        <div className="segmented" role="group" aria-label="Chart granularity">
          <button className={perLabel ? "active" : ""} onClick={() => setPerLabel(true)}>per configuration (mean)</button>
          <button className={!perLabel ? "active" : ""} onClick={() => setPerLabel(false)}>per run</button>
        </div>
        <button className="link" onClick={load}>refresh</button>
      </div>

      {runs.length > scoped.length && (
        <p className="muted small-text">
          {runs.length - scoped.length} of {runs.length} runs hidden by the filters above
          {cleanOnly && " (smoke runs from an uncommitted tree are hidden by “measurements only”)"}.
        </p>
      )}
      {allConfigs.length > 0 && (
        <div className="config-chips" role="group" aria-label="Configurations shown">
          <span className="muted small-text">Shown:</span>
          {allConfigs.map((c) => (
            <label key={c.key} className={`chip ${hidden.has(c.key) ? "" : "on"}`}>
              <input type="checkbox" checked={!hidden.has(c.key)} onChange={() => setHidden((h) => toggle(h, c.key))} />
              <span className={`dot ${c.role}`} aria-hidden />{c.label}
            </label>
          ))}
          {hidden.size > 0 && <button className="link" onClick={() => setHidden(new Set())}>show all</button>}
        </div>
      )}
      {error && <div className="banner error">{error}</div>}

      <div className="chart-grid">
        {options.evaluators.map((ev) => (
          <div className="card" key={ev.name}>
            <h2>Cost vs F1 — {ev.name}{ev.name === options.defaults["evaluation.primary"] ? " (primary)" : ""}</h2>
            <CostF1Chart points={toPoints(visible, ev.name, perLabel)} baselines={toBaselines(visible, ev.name, linePlans(ev.name))}
              evaluator={ev.name} perLabel={perLabel} onPick={onOpenRun} />
          </div>
        ))}
      </div>

      <div className="card table-card">
        <h2>Configurations <span className="muted">({configs.length}, {visible.length} runs; click a row for its runs)</span></h2>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>configuration</th><th>role</th><th>preprocessing from</th><th>context given to the LLM</th>
                <th className="num">runs ok</th>
                {options.evaluators.map((ev) => <th key={ev.name} className="num">F1 {ev.name}</th>)}
                <th className="num">input tokens</th><th className="num">output tokens</th><th className="num">cost / run</th>
              </tr>
            </thead>
            <tbody>
              {configs.map((c) => {
                const open = expanded.has(c.key);
                const first = c.runs[0];
                return (
                  <Fragment key={c.key}>
                    <tr className="config-row" onClick={() => setExpanded((x) => toggle(x, c.key))} tabIndex={0}
                      onKeyDown={(e) => e.key === "Enter" && setExpanded((x) => toggle(x, c.key))} aria-expanded={open}>
                      <td><span className="caret" aria-hidden>{open ? "▾" : "▸"}</span> {c.label}</td>
                      <td><span className={`role ${c.role}`}>{c.role}</span></td>
                      <td>{runKind(first)}</td>
                      <td className="muted">{contextCell(first)}</td>
                      <td className="num">{c.ok.length} / {c.runs.length}</td>
                      {options.evaluators.map((ev) => <F1Cell key={ev.name} runs={c.ok} evaluator={ev.name} />)}
                      <TokenCells runs={c.runs} />
                      <td className="num">{fmtUsd(mean(c.runs.map((r) => r.totals.cost_usd ?? 0)))}</td>
                    </tr>
                    {open && c.runs.map((r) => (
                      <tr key={r.run_id} className={`run-row ${openRunId === r.run_id ? "selected" : ""}`} onClick={() => onOpenRun(r.run_id)}
                        tabIndex={0} onKeyDown={(e) => e.key === "Enter" && onOpenRun(r.run_id)}>
                        <td className="mono small-text">{fmtTime(r.started_at)} · {r.run_id}</td>
                        <td><span className={`status ${r.status}`}>{r.status}</span></td>
                        <td className="muted small-text">{r.error ? `${r.failed_node}: ${r.error.slice(0, 80)}` : `${r.plan_n_steps || "–"} steps`}</td>
                        <td className="small-text">{r.git_commit?.slice(0, 7) ?? "?"} {r.git_dirty ? <span className="flag">dirty</span> : r.git_dirty === false ? "clean" : ""}</td>
                        <td />
                        {options.evaluators.map((ev) => <F1Cell key={ev.name} runs={r.status === "ok" ? [r] : []} evaluator={ev.name} />)}
                        <TokenCells runs={[r]} />
                        <td className="num">{fmtUsd(r.totals.cost_usd)}</td>
                      </tr>
                    ))}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {openRunId && <RunDetailPanel runId={openRunId} onClose={() => onOpenRun(null)} />}
    </div>
  );
}
