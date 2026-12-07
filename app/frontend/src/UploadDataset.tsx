import { useState } from "react";
import { api, type DatasetPreview } from "./api";

/** Upload a CSV as a new dataset: preview -> pick target + positive class -> register.
 *  The server saves it, freezes its split and generates a floor plan; the agent and the
 *  pure-LLM baseline then run on it like on Adult. */
export default function UploadDataset({ existing, onDone, onCancel }: {
  existing: string[];
  onDone: (name: string, floorPlan: string | null) => void;
  onCancel: () => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<DatasetPreview | null>(null);
  const [name, setName] = useState("");
  const [target, setTarget] = useState("");
  const [positive, setPositive] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const pick = async (f: File | null) => {
    setFile(f);
    setPreview(null);
    setError(null);
    if (!f) return;
    setName(f.name.replace(/\.[^.]+$/, "").toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/^[^a-z]+/, "").slice(0, 40));
    setBusy(true);
    try {
      const p = await api.previewDataset(f);
      setPreview(p);
      // Guess: the last column with 2-10 distinct values (targets usually come last).
      const guess = [...p.columns].reverse().find((c) => c.n_unique >= 2 && c.n_unique <= 10 && c.n_missing === 0);
      setTarget(guess?.name ?? "");
      setPositive(guess ? minority(guess.values) : "");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const targetCol = preview?.columns.find((c) => c.name === target);
  const nameTaken = existing.includes(name);

  const submit = async () => {
    if (!file || !preview) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.uploadDataset(file, { name, target_column: target, positive_class: positive, sep: preview.sep });
      onDone(res.name, res.floor_plan);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="upload card">
      <h3>Upload a dataset (CSV, binary classification)</h3>
      <input type="file" accept=".csv,.txt,.tsv,text/csv" onChange={(e) => pick(e.target.files?.[0] ?? null)} />
      {busy && <p className="muted">Working…</p>}
      {preview && (
        <>
          <p className="muted small-text">
            {preview.n_rows.toLocaleString()} rows · {preview.columns.length} columns · separator “{preview.sep === "\t" ? "tab" : preview.sep}”
          </p>
          <div className="row">
            <label className="field">
              <span>Name</span>
              <input value={name} onChange={(e) => setName(e.target.value)} />
              {nameTaken && <span className="flag">name already used</span>}
            </label>
            <label className="field">
              <span>Target column</span>
              <select value={target} onChange={(e) => {
                setTarget(e.target.value);
                const col = preview.columns.find((c) => c.name === e.target.value);
                setPositive(col ? minority(col.values) : "");
              }}>
                <option value="">—</option>
                {preview.columns.map((c) => (
                  <option key={c.name} value={c.name} disabled={c.n_unique < 2 || c.n_missing > 0}>
                    {c.name} ({c.n_unique} values{c.n_missing ? `, ${c.n_missing} missing` : ""})
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Positive class (scored by F1)</span>
              <select value={positive} onChange={(e) => setPositive(e.target.value)} disabled={!targetCol}>
                {targetCol?.values.map((v) => <option key={v.value} value={v.value}>{v.value} ({v.count})</option>)}
              </select>
            </label>
          </div>
          {targetCol && targetCol.n_unique > 2 && (
            <p className="muted small-text">{targetCol.n_unique} classes: scored as “{positive}” vs. the rest.</p>
          )}
          <p className="muted small-text">
            On upload: the file is stored under data/raw/uploads (not in git), a stratified 80/20 split is frozen and a
            floor plan (ordinal codes + median fill) is generated.
          </p>
        </>
      )}
      {error && <div className="banner error">{error}</div>}
      <div className="row">
        <button type="button" className="primary" disabled={!preview || !target || !positive || !name || nameTaken || busy} onClick={submit}>
          Upload and freeze split
        </button>
        <button type="button" className="link" onClick={onCancel}>cancel</button>
      </div>
    </div>
  );
}

/** Default positive class: the rarer value (e.g. "Yes" for churn, ">50K" for Adult). */
function minority(values: { value: string; count: number }[]): string {
  return values.length ? [...values].sort((a, b) => a.count - b.count)[0].value : "";
}
