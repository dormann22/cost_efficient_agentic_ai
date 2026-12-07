import { useCallback, useEffect, useState } from "react";
import { api, type Options } from "./api";
import RunTab from "./RunTab";
import ResultsTab from "./ResultsTab";

type Tab = "run" | "results";

export default function App() {
  // The active tab lives in the URL hash (#run / #results) so it survives reloads and can be bookmarked.
  const [tab, setTabState] = useState<Tab>(() => (window.location.hash === "#results" ? "results" : "run"));
  const setTab = (t: Tab) => {
    setTabState(t);
    window.history.replaceState(null, "", `#${t}`);
  };
  const [options, setOptions] = useState<Options | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Bumped when a job finishes, so the Results tab reloads the run list.
  const [runsVersion, setRunsVersion] = useState(0);
  const [openRunId, setOpenRunId] = useState<string | null>(null);

  const loadOptions = useCallback(() => {
    api.options().then(setOptions).catch((e: Error) => setError(e.message));
  }, []);
  useEffect(loadOptions, [loadOptions]);

  const showRun = (runId: string) => {
    setOpenRunId(runId);
    setTab("results");
  };

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">agentprep</div>
        <nav className="tabs" role="tablist">
          <button role="tab" aria-selected={tab === "run"} className={tab === "run" ? "active" : ""} onClick={() => setTab("run")}>
            Run
          </button>
          <button role="tab" aria-selected={tab === "results"} className={tab === "results" ? "active" : ""} onClick={() => setTab("results")}>
            Results
          </button>
        </nav>
        {options && (
          <div className={`git ${options.git.git_dirty ? "dirty" : "clean"}`} title="Git state of code/config (logs/ ignored)">
            {options.git.git_commit?.slice(0, 7) ?? "no git"} · {options.git.git_dirty ? "uncommitted changes" : "clean"}
          </div>
        )}
      </header>

      <main>
        {error && <div className="banner error">API not reachable: {error}. Start it with <code>python -m uvicorn app.backend.server:app --port 8000</code>.</div>}
        {!options && !error && <p className="muted">Loading…</p>}
        {options && (
          <>
            <div hidden={tab !== "run"}>
              <RunTab
                options={options}
                onJobFinished={() => {
                  setRunsVersion((v) => v + 1);
                  loadOptions();
                }}
                onDatasetsChanged={loadOptions}
                onOpenRun={showRun}
              />
            </div>
            <div hidden={tab !== "results"}>
              <ResultsTab
                options={options}
                version={runsVersion}
                openRunId={openRunId}
                onOpenRun={setOpenRunId}
              />
            </div>
          </>
        )}
      </main>
    </div>
  );
}
