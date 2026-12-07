import { useEffect, useMemo, useRef, useState } from "react";
import FullTest from "./FullTest";
import UploadDataset from "./UploadDataset";
import { api, fmtUsd, type Estimate, type Job, type Options, type Overrides, type RunEvent, type SuiteEstimate } from "./api";

type Values = Record<string, unknown>;

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/** Only the keys that differ from config.yaml become --set overrides, so the
 *  generated command stays short and says exactly what was changed. */
function diffOverrides(values: Values, defaults: Values): Overrides {
  const out: Overrides = {};
  for (const [k, v] of Object.entries(values)) if (!same(v, defaults[k])) out[k] = v;
  return out;
}

function toggle(list: string[], item: string, order: string[]): string[] {
  const next = list.includes(item) ? list.filter((x) => x !== item) : [...list, item];
  return order.filter((x) => next.includes(x));
}

export default function RunTab({
  options,
  onJobFinished,
  onDatasetsChanged,
  onOpenRun,
}: {
  options: Options;
  onJobFinished: () => void;
  onDatasetsChanged: () => void;
  onOpenRun: (runId: string) => void;
}) {
  const [values, setValues] = useState<Values>(() => ({ ...options.defaults }));
  const [label, setLabel] = useState("");
  const [repeats, setRepeats] = useState(1);
  const [estimate, setEstimate] = useState<Estimate | null>(null);
  const [estimateError, setEstimateError] = useState<string | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [startError, setStartError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [uploading, setUploading] = useState(false);

  // Switching dataset also switches the fixed plan to that dataset's floor (uploads) or
  // back to the configured default (the dataset in config.yaml).
  const selectDataset = (name: string, floorPlan?: string | null) => {
    const ds = options.datasets.find((d) => d.name === name);
    const plan = name === options.defaults["data.active"] ? options.defaults["pipeline.fixed_plan"] : floorPlan ?? ds?.floor_plan ?? null;
    setValues((v) => ({ ...v, "data.active": name, "pipeline.fixed_plan": plan }));
  };

  const set = (key: string, value: unknown) => setValues((v) => ({ ...v, [key]: value }));
  const nodes = values["pipeline.nodes"] as string[];
  const has = (n: string) => nodes.includes(n);
  const baselineMode = has("llm_baseline");
  const tierKey = baselineMode ? "llm_baseline.tier" : "planner.tier";
  const tier = values[tierKey] as string;
  const agentNodes = options.node_order.filter((n) => n !== "llm_baseline");
  const sections = values["context.sections"] as string[];
  const evaluators = values["evaluation.evaluators"] as string[];
  const opsEnabled = values["ops.enabled"] as string[];
  const overrides = useMemo(() => diffOverrides(values, options.defaults), [values, options.defaults]);
  const request = useMemo(
    () => ({ overrides, label: label.trim() || null, repeats }),
    [overrides, label, repeats],
  );

  // Debounced estimate (also validates the config server-side).
  const seq = useRef(0);
  useEffect(() => {
    const mine = ++seq.current;
    const t = setTimeout(() => {
      api
        .estimate(request)
        .then((e) => mine === seq.current && (setEstimate(e), setEstimateError(null)))
        .catch((e: Error) => mine === seq.current && (setEstimate(null), setEstimateError(e.message)));
    }, 350);
    return () => clearTimeout(t);
  }, [request]);

  // Poll jobs while one is running; tell the parent when one finishes.
  const running = jobs.some((j) => j.status === "running");
  const prevRunning = useRef<Set<string>>(new Set());
  useEffect(() => {
    let alive = true;
    const tick = () =>
      api.jobs().then((js) => {
        if (!alive) return;
        const nowRunning = new Set(js.filter((j) => j.status === "running").map((j) => j.id));
        if ([...prevRunning.current].some((id) => !nowRunning.has(id))) onJobFinished();
        prevRunning.current = nowRunning;
        setJobs(js);
      });
    tick();
    if (!running) return () => void (alive = false);
    const t = setInterval(tick, 1200);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [running, onJobFinished]);

  const warnings: string[] = [];
  if (options.git.git_dirty) warnings.push("Uncommitted code/config changes: these runs are smoke tests, not valid measurements.");
  if (!has("executor") && !baselineMode && has("evaluator")) warnings.push("Without the executor the evaluator scores the raw data (fails on Adult).");
  if (!has("planner") && has("executor") && !values["pipeline.fixed_plan"]) warnings.push("No planner and no fixed plan selected.");
  if (estimate && estimate.cost_per_run_usd > options.budget_usd_per_run)
    warnings.push(`Estimated cost per run exceeds the budget ($${options.budget_usd_per_run}); calls will be refused.`);
  if (estimate && estimate.planner && !estimate.priced) warnings.push(`No price configured for ${estimate.model}: cost will be logged as unknown.`);

  const start = async () => {
    setStartError(null);
    if (estimate?.planner) {
      const ok = window.confirm(
        `This makes ${repeats} real API call(s) to ${estimate.model}.\nEstimated cost: ${fmtUsd(estimate.cost_total_usd)} (cache-free).\n\nStart?`,
      );
      if (!ok) return;
    }
    try {
      const job = await api.startJob(request);
      setJobs((js) => [job, ...js]);
    } catch (e) {
      setStartError((e as Error).message);
    }
  };

  const startSuite = async (suite: string, suiteOverrides: Overrides, est: SuiteEstimate) => {
    setStartError(null);
    const ok = window.confirm(
      `Full test "${suite}" v${est.version} on ${est.dataset}: ${est.total_runs} runs in ${est.entries.filter((e) => !e.skipped).length} configurations.
` +
      `Estimated cost: ${fmtUsd(est.cost_total_usd)} (cache-free; repeats may hit the prompt cache and cost less).

Start?`,
    );
    if (!ok) return;
    try {
      const job = await api.startJob({ overrides: suiteOverrides, label: null, repeats: 1, suite });
      setJobs((js) => [job, ...js]);
    } catch (e) {
      setStartError((e as Error).message);
    }
  };

  // The pure-LLM baseline runs only as context(samples) -> llm_baseline -> evaluator
  // (enforced by the config validator); the mode switch sets exactly that.
  const setMode = (baseline: boolean) =>
    setValues((v) => baseline
      ? { ...v, "pipeline.nodes": ["context", "llm_baseline", "evaluator"], "context.sections": ["samples"],
          "context.sample_rows": Math.max(100, v["context.sample_rows"] as number) }
      : { ...v, "pipeline.nodes": options.defaults["pipeline.nodes"], "context.sections": options.defaults["context.sections"],
          "context.sample_rows": options.defaults["context.sample_rows"] });

  const reset = () => {
    setValues({ ...options.defaults });
    setLabel("");
    setRepeats(1);
  };

  return (
    <div className="run-layout">
      <form className="run-form" onSubmit={(e) => e.preventDefault()}>
        <section>
          <h2>Data</h2>
          <label className="field">
            <span>Dataset</span>
            <select value={values["data.active"] as string} onChange={(e) => selectDataset(e.target.value)}>
              {options.datasets.map((d) => (
                <option key={d.name} value={d.name} disabled={!d.has_frozen_split}>
                  {d.name} — {d.task}, target “{d.target_column}”{d.has_frozen_split ? "" : " (no frozen split)"}
                </option>
              ))}
            </select>
          </label>
          {uploading ? (
            <UploadDataset
              existing={options.datasets.map((d) => d.name)}
              onCancel={() => setUploading(false)}
              onDone={(name, floorPlan) => {
                setUploading(false);
                onDatasetsChanged();
                selectDataset(name, floorPlan);
              }}
            />
          ) : (
            <button type="button" className="link" onClick={() => setUploading(true)}>+ upload a dataset (CSV)</button>
          )}
        </section>

        <section>
          <h2>Pipeline</h2>
          <div className="segmented" role="group" aria-label="What runs">
            <button type="button" className={!baselineMode ? "active" : ""} onClick={() => setMode(false)}>Agent</button>
            <button type="button" className={baselineMode ? "active" : ""} onClick={() => setMode(true)}>Pure LLM baseline</button>
          </div>
          {baselineMode ? (
            <p className="muted">
              context (raw sample rows only) → llm_baseline (the model writes pandas code; run with fit on train rows,
              transform on all rows) → evaluator. No schema, statistics, op library or plan.
            </p>
          ) : (
          <div className="chips" role="group" aria-label="Nodes">
            {agentNodes.map((n, i) => (
              <span key={n} className="node-chip-wrap">
                {i > 0 && <span className="arrow" aria-hidden>→</span>}
                <label className={`chip ${has(n) ? "on" : ""}`}>
                  <input type="checkbox" checked={has(n)} onChange={() => set("pipeline.nodes", toggle(nodes, n, agentNodes))} />
                  {n}
                </label>
              </span>
            ))}
          </div>
          )}
          {!has("planner") && has("executor") && (
            <label className="field">
              <span>Fixed plan (runs instead of the planner)</span>
              <select value={(values["pipeline.fixed_plan"] as string) ?? ""} onChange={(e) => set("pipeline.fixed_plan", e.target.value || null)}>
                <option value="">—</option>
                {options.plans.map((p) => (
                  <option key={p} value={p}>{p}</option>
                ))}
              </select>
            </label>
          )}
        </section>

        {has("context") && (
          <section>
            <h2>Context shown to the {baselineMode ? "model" : "planner"}</h2>
            {!baselineMode && <div className="chips">
              {options.context_sections.map((s) => (
                <label key={s} className={`chip ${sections.includes(s) ? "on" : ""}`}>
                  <input type="checkbox" checked={sections.includes(s)} onChange={() => set("context.sections", toggle(sections, s, options.context_sections))} />
                  {s}
                </label>
              ))}
            </div>}
            <div className="row">
              {sections.includes("samples") && (
                <label className="field small">
                  <span>Sample rows (train only)</span>
                  <input type="number" min={0} max={20000} value={values["context.sample_rows"] as number}
                    onChange={(e) => set("context.sample_rows", Math.max(0, Number(e.target.value)))} />
                </label>
              )}
              <label className="field small">
                <span>Format</span>
                <select value={values["context.format"] as string} onChange={(e) => set("context.format", e.target.value)}>
                  {options.context_formats.map((f) => <option key={f}>{f}</option>)}
                </select>
              </label>
            </div>
          </section>
        )}

        {(has("planner") || baselineMode) && (
          <section>
            <h2>{baselineMode ? "Baseline model" : "Planner model"}</h2>
            <div className="row">
              <label className="field small">
                <span>Tier</span>
                <select value={tier} onChange={(e) => set(tierKey, e.target.value)}>
                  {options.tiers.map((t) => <option key={t}>{t}</option>)}
                </select>
              </label>
              <label className="field">
                <span>Model ({tier} tier)</span>
                <select value={values[`models.${tier}.name`] as string} onChange={(e) => set(`models.${tier}.name`, e.target.value)}>
                  {options.priced_models.map((m) => <option key={m}>{m}</option>)}
                </select>
              </label>
              <label className="field small">
                <span>Reasoning effort</span>
                <select
                  value={(values[`models.${tier}.reasoning_effort`] as string | null) ?? ""}
                  onChange={(e) => set(`models.${tier}.reasoning_effort`, e.target.value || null)}
                >
                  {options.reasoning_efforts.map((r) => (
                    <option key={r ?? "default"} value={r ?? ""}>{r ?? "(provider default)"}</option>
                  ))}
                </select>
              </label>
            </div>
          </section>
        )}

        {(has("planner") || has("executor")) && (
          <section>
            <h2>Operations the executor accepts</h2>
            <div className="chips wrap">
              {options.ops.map((o) => (
                <label key={o.name} className={`chip ${opsEnabled.includes(o.name) ? "on" : ""}`} title={o.description}>
                  <input type="checkbox" checked={opsEnabled.includes(o.name)}
                    onChange={() => set("ops.enabled", toggle(opsEnabled, o.name, options.ops.map((x) => x.name)))} />
                  {o.name}
                </label>
              ))}
            </div>
          </section>
        )}

        {has("evaluator") && (
          <section>
            <h2>Evaluators</h2>
            <div className="row">
              <div className="chips">
                {options.evaluators.map((ev) => (
                  <label key={ev.name} className={`chip ${evaluators.includes(ev.name) ? "on" : ""}`} title={ev.version}>
                    <input type="checkbox" checked={evaluators.includes(ev.name)} onChange={() => {
                      const next = toggle(evaluators, ev.name, options.evaluators.map((x) => x.name));
                      if (next.length === 0) return;
                      setValues((v) => ({
                        ...v,
                        "evaluation.evaluators": next,
                        "evaluation.primary": next.includes(v["evaluation.primary"] as string) ? v["evaluation.primary"] : next[0],
                      }));
                    }} />
                    {ev.name} <span className="muted">{ev.version}</span>
                  </label>
                ))}
              </div>
              <label className="field small">
                <span>Primary</span>
                <select value={values["evaluation.primary"] as string} onChange={(e) => set("evaluation.primary", e.target.value)}>
                  {evaluators.map((e) => <option key={e}>{e}</option>)}
                </select>
              </label>
            </div>
          </section>
        )}

        <section>
          <h2>Run</h2>
          <div className="row">
            <label className="field">
              <span>Label</span>
              <input value={label} placeholder="e.g. M1-full" onChange={(e) => setLabel(e.target.value)} />
            </label>
            <label className="field small">
              <span>Repeats</span>
              <input type="number" min={1} max={50} value={repeats} onChange={(e) => setRepeats(Math.min(50, Math.max(1, Number(e.target.value))))} />
            </label>
          </div>
          <button type="button" className="link" onClick={reset}>Reset to config.yaml</button>
        </section>
      </form>

      <aside className="run-side">
        <div className="card sticky">
          <h2>Estimate</h2>
          {estimateError && <div className="banner error">{estimateError}</div>}
          {estimate && (
            <>
              <div className="stat-row">
                <div className="stat">
                  <div className="stat-value">{fmtUsd(estimate.cost_total_usd)}</div>
                  <div className="stat-label">total, {repeats} run{repeats > 1 ? "s" : ""}</div>
                </div>
                <div className="stat">
                  <div className="stat-value">{estimate.planner ? estimate.input_tokens.toLocaleString() : "0"}</div>
                  <div className="stat-label">input tokens / run</div>
                </div>
                <div className="stat">
                  <div className="stat-value">{estimate.planner ? `~${estimate.output_tokens}` : "0"}</div>
                  <div className="stat-label">output tokens / run</div>
                </div>
              </div>
              <p className="muted small-text">
                {estimate.planner
                  ? `${estimate.model}; input from the real rendered prompt, output = ${estimate.output_tokens_source}. Cache-free price (repeats may hit the prompt cache and cost less).`
                  : "No planner: no LLM calls, free."}
              </p>
              <div className="command">
                <code>{estimate.command}</code>
                <button type="button" className="link" onClick={() => {
                  navigator.clipboard.writeText(estimate.command);
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1500);
                }}>{copied ? "copied" : "copy"}</button>
              </div>
            </>
          )}
          {warnings.map((w) => <div key={w} className="banner warn">{w}</div>)}
          {startError && <div className="banner error">{startError}</div>}
          <button type="button" className="primary" disabled={!estimate || running} onClick={start}>
            {running ? "A job is running…" : estimate?.planner ? `Start (${fmtUsd(estimate.cost_total_usd)})` : "Start"}
          </button>
        </div>

        {options.suites.length > 0 && (
          <FullTest options={options} dataset={values["data.active"] as string} running={running} onStart={startSuite} />
        )}

        <JobList jobs={jobs} nodeOrder={options.node_order} onOpenRun={onOpenRun}
          onStop={(id) => api.stopJob(id).then((j) => setJobs((js) => js.map((x) => (x.id === id ? j : x))))} />
      </aside>
    </div>
  );
}

function nodeStates(events: RunEvent[]): Record<string, "running" | "done" | "error"> {
  const out: Record<string, "running" | "done" | "error"> = {};
  for (const e of events) {
    if (e.event === "node_start") out[e.node] = "running";
    if (e.event === "node_done") out[e.node] = "done";
    if (e.event === "node_error") out[e.node] = "error";
  }
  return out;
}

function JobList({ jobs, nodeOrder, onOpenRun, onStop }: {
  jobs: Job[];
  nodeOrder: string[];
  onOpenRun: (id: string) => void;
  onStop: (id: string) => void;
}) {
  if (jobs.length === 0) return null;
  return (
    <div className="card">
      <h2>Jobs (this server session)</h2>
      {jobs.map((j) => {
        const states = j.live ? nodeStates(j.live.events) : {};
        return (
          <div key={j.id} className="job">
            <div className="job-head">
              <span className={`status ${j.status}`}>{j.status}</span>
              <strong>{j.label ?? "(no label)"}</strong>
              <span className="muted">{j.run_ids.length}/{j.repeats} runs</span>
              {j.status === "running" && <button type="button" className="link danger" onClick={() => onStop(j.id)}>stop</button>}
            </div>
            {j.stage && j.status === "running" && (
              <div className="muted small-text">configuration {j.stage.index}/{j.stage.of}: <strong>{j.stage.label}</strong> ×{j.stage.repeats}</div>
            )}
            {j.live && (
              <div className="progress" aria-label={`Run ${j.live.run_index} progress`}>
                <span className="muted">run {j.live.run_index}:</span>
                {nodeOrder.map((n) => <span key={n} className={`pnode ${states[n] ?? ""}`}>{n}</span>)}
              </div>
            )}
            {j.run_ids.length > 0 && (
              <div className="run-links">
                {j.run_ids.map((id) => <button key={id} type="button" className="link" onClick={() => onOpenRun(id)}>{id}</button>)}
              </div>
            )}
            <details>
              <summary>output</summary>
              <pre className="log">{j.lines.join("\n") || "(no output yet)"}</pre>
            </details>
          </div>
        );
      })}
    </div>
  );
}
