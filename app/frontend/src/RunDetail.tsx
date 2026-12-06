import { useEffect, useState } from "react";
import { api, fmtF1, fmtTime, fmtUsd, runKind, type RunDetail } from "./api";

export default function RunDetailPanel({ runId, onClose }: { runId: string; onClose: () => void }) {
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setDetail(null);
    api.run(runId).then(setDetail).catch((e: Error) => setError(e.message));
  }, [runId]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const s = detail?.summary;
  const latencies = (detail?.record.node_latency_s ?? {}) as Record<string, number>;
  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside className="drawer" role="dialog" aria-label={`Run ${runId}`} onClick={(e) => e.stopPropagation()}>
        <div className="drawer-head">
          <div>
            <h2>{s?.label ?? "(no label)"} <span className={`status ${s?.status ?? ""}`}>{s?.status}</span></h2>
            <div className="muted mono">{runId}{s && ` · ${fmtTime(s.started_at)} · ${s.git_commit?.slice(0, 7) ?? "?"}${s.git_dirty ? " (dirty)" : ""}`}</div>
          </div>
          <button className="link" onClick={onClose} aria-label="Close">close ✕</button>
        </div>
        {error && <div className="banner error">{error}</div>}
        {!detail && !error && <p className="muted">Loading…</p>}
        {detail && s && (
          <div className="drawer-body">
            {s.error && <div className="banner error"><strong>{s.failed_node}</strong>: {s.error}</div>}

            <div className="stat-row">
              {Object.entries(s.scores).map(([name, sc]) => (
                <div className="stat" key={name}>
                  <div className="stat-value">{fmtF1(sc.f1)}</div>
                  <div className="stat-label">F1 {name}{name === s.primary_evaluator ? " (primary)" : ""}{sc.converged === false ? ", not converged" : ""}</div>
                </div>
              ))}
              <div className="stat">
                <div className="stat-value">{fmtUsd(s.totals.cost_usd)}</div>
                <div className="stat-label">{s.totals.llm_calls ?? 0} LLM call(s)</div>
              </div>
            </div>

            <dl className="facts">
              <dt>{s.role === "llm_baseline" ? "Code from" : "Plan from"}</dt><dd>{runKind(s)}</dd>
              <dt>Nodes</dt><dd>{s.nodes.join(" → ")}</dd>
              <dt>Context</dt><dd>{s.nodes.includes("context") ? `${(s.context_sections ?? []).join(", ")}${s.context_format ? ` (${s.context_format})` : ""}` : "none"}</dd>
              <dt>Tokens</dt>
              <dd>
                in {s.totals.input_tokens ?? 0} (cached {s.totals.cached_input_tokens ?? 0}, cache-written {s.totals.cache_write_input_tokens ?? 0}),
                out {s.totals.output_tokens ?? 0} (reasoning {s.totals.reasoning_tokens ?? 0})
              </dd>
              <dt>Node latency</dt>
              <dd>{Object.entries(latencies).map(([n, t]) => `${n} ${t.toFixed(2)}s`).join(" · ") || "–"}</dd>
            </dl>

            {detail.generated_code != null ? (
              <>
                <h3>Generated code <span className="muted small-text">(run in the harness: fit on train rows, transform on all rows)</span></h3>
                <pre className="log code">{detail.generated_code}</pre>
              </>
            ) : <>
            <h3>Plan {detail.plan_origin && <span className="muted small-text">({detail.plan_origin})</span>}</h3>
            {detail.plan ? (
              <div className="table-scroll">
                <table className="plan">
                  <thead><tr><th>#</th><th>op</th><th>columns</th><th>params</th><th>rationale</th></tr></thead>
                  <tbody>
                    {detail.plan.steps.map((st, i) => (
                      <tr key={i}>
                        <td className="num">{i + 1}</td>
                        <td className="mono">{st.op}</td>
                        <td>{st.columns.join(", ")}</td>
                        <td className="mono">{Object.keys(st.params ?? {}).length ? JSON.stringify(st.params) : "–"}</td>
                        <td className="muted">{st.rationale || "–"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : <p className="muted">No plan recorded.</p>}
            </>}

            {detail.calls.map((c, i) => (
              <div key={i} className="call">
                <h3>LLM call {i + 1}: {c.node} · {c.model_id_returned ?? c.model} · {c.latency_s.toFixed(1)}s · {fmtUsd(c.cost_usd)}</h3>
                <details><summary>system prompt</summary><pre className="log">{c.prompt.system}</pre></details>
                <details open><summary>user prompt (what the model saw)</summary><pre className="log">{c.prompt.user}</pre></details>
                <details><summary>response</summary><pre className="log">{prettyJson(c.response)}</pre></details>
                {c.error && <div className="banner error">{c.error}</div>}
              </div>
            ))}

            <details>
              <summary>events ({detail.events.length})</summary>
              <pre className="log">{detail.events.map((e) => `${e.ts.slice(11, 23)}  ${e.node.padEnd(10)} ${e.event}${e.latency_s != null ? `  ${e.latency_s.toFixed(3)}s` : ""}${e.reason ? `  ${e.reason}` : ""}${e.error ? `  ${e.error}` : ""}`).join("\n")}</pre>
            </details>
            <details>
              <summary>effective config snapshot</summary>
              <pre className="log">{JSON.stringify(detail.record.config, null, 2)}</pre>
            </details>
          </div>
        )}
      </aside>
    </div>
  );
}

function prettyJson(text: string | undefined) {
  if (!text) return "(none)";
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}
