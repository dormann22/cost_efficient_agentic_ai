import { useEffect, useState } from "react";
import { api, fmtUsd, type Options, type SuiteEstimate } from "./api";

/** "Full test": runs every configuration of a suite (suites/<name>.yaml) on the dataset
 *  chosen in the form. Only the dataset is taken from the form; the suite file decides
 *  everything else, so a full test means the same thing on every dataset. */
export default function FullTest({ options, dataset, running, onStart }: {
  options: Options;
  dataset: string;
  running: boolean;
  onStart: (suite: string, overrides: Record<string, unknown>, estimate: SuiteEstimate) => Promise<void>;
}) {
  const [suite, setSuite] = useState(options.suites.find((s) => s.name === "full_test")?.name ?? options.suites[0]?.name);
  const [est, setEst] = useState<SuiteEstimate | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const overrides = dataset === options.defaults["data.active"] ? {} : { "data.active": dataset };

  useEffect(() => {
    if (!suite) return;
    let alive = true;
    setLoading(true);
    api
      .suiteEstimate(suite, overrides)
      .then((e) => alive && (setEst(e), setError(null)))
      .catch((e: Error) => alive && (setEst(null), setError(e.message)))
      .finally(() => alive && setLoading(false));
    return () => void (alive = false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [suite, dataset]);

  if (!suite) return null;
  const skipped = est?.entries.filter((e) => e.skipped) ?? [];
  const meta = options.suites.find((s) => s.name === suite);

  return (
    <div className="card">
      <h2>Full test</h2>
      {options.suites.length > 1 && (
        <label className="field">
          <span>Suite</span>
          <select value={suite} onChange={(e) => setSuite(e.target.value)}>
            {options.suites.map((s) => <option key={s.name} value={s.name}>{s.name} v{s.version}</option>)}
          </select>
        </label>
      )}
      <p className="muted small-text">
        {meta?.description.replace(/\.?$/, ".")} Runs on <strong>{dataset}</strong> (the dataset chosen in the form); every other setting comes
        from <code>suites/{suite}.yaml</code> v{meta?.version}, not from the form.
      </p>
      {error && <div className="banner error">{error}</div>}
      {loading && !est && <p className="muted small-text">estimating…</p>}
      {est && (
        <>
          <div className="stat-row">
            <div className="stat">
              <div className="stat-value">{fmtUsd(est.cost_total_usd)}</div>
              <div className="stat-label">total, cache-free</div>
            </div>
            <div className="stat">
              <div className="stat-value">{est.total_runs}</div>
              <div className="stat-label">runs</div>
            </div>
            <div className="stat">
              <div className="stat-value">{est.entries.length - skipped.length}/{est.entries.length}</div>
              <div className="stat-label">configurations</div>
            </div>
          </div>
          <table className="suite-table">
            <thead>
              <tr><th>Configuration</th><th className="num">Runs</th><th className="num">Est. $</th></tr>
            </thead>
            <tbody>
              {est.entries.map((e) => (
                <tr key={e.label} className={e.skipped ? "skipped" : ""} title={e.skipped ?? JSON.stringify(e.overrides)}>
                  <td><span className="suite-label">{e.label}</span>{e.skipped && <div className="muted small-text">skipped: {e.skipped.replace(/^dataset '[^']+' /, "")}</div>}</td>
                  <td className="num">{e.skipped ? "–" : `×${e.repeats}`}</td>
                  <td className="num">{e.skipped ? "–" : e.estimate?.planner ? fmtUsd(e.estimate.cost_total_usd) : "free"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!est.priced && <div className="banner warn">Some configuration uses a model without a configured price.</div>}
          <div className="command"><code>{est.command}</code></div>
        </>
      )}
      <button type="button" className="primary" disabled={!est || running || est.total_runs === 0}
        onClick={() => est && onStart(suite, overrides, est)}>
        {running ? "A job is running…" : est ? `Run full test (${fmtUsd(est.cost_total_usd)})` : "Run full test"}
      </button>
    </div>
  );
}
