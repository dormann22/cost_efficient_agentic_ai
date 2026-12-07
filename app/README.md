# agentprep runner (local UI)

React frontend (`app/frontend`) + a small FastAPI server (`app/backend/server.py`).
The server never runs pipeline logic itself: a run started from the UI is a subprocess
of `scripts/run_linear.py` (or `scripts/run_suite.py` for a full test) with `--set`
overrides — the same command shown in the UI —
so UI runs and shell runs are identical and logged the same way. Results are read
from `logs/`.

## Run it

From the repo root, venv active:

```powershell
pip install -r requirements.txt
cd app/frontend; npm install; npm run build; cd ../..
python -m uvicorn app.backend.server:app --port 8000
# open http://127.0.0.1:8000
```

Development (hot reload): start the server as above, then `cd app/frontend; npm run dev`
and open http://127.0.0.1:5173 (it forwards `/api` to :8000).

Localhost only, no authentication — don't expose the port.

## What it does

- **Run**: dataset, nodes, fixed plan, context sections / sample rows / format, planner
  tier / model / reasoning effort, ops, evaluators, label, repeats. Shows a cost
  estimate (input tokens from the real rendered prompt, output from earlier runs), the
  exact CLI command, warnings (uncommitted changes = not a valid measurement, budget),
  and live progress per node. One job at a time; jobs can be stopped.
- **Full test**: runs every configuration of a suite (`suites/full_test.yaml`) on the
  dataset chosen in the form, as one job (`scripts/run_suite.py --suite full_test`).
  Lists the configurations with repeats, per-configuration and total cost estimate,
  and the ones skipped on this dataset (e.g. no handmade reference); the job shows
  which configuration is running. Only the dataset comes from the form.
- **Results**: every run in `logs/runs.jsonl` with filters (label, status, clean tree
  only), a cost–F1 scatter (per run or mean per label, rf or logreg), and a detail
  panel per run: scores, tokens, plan steps, the exact prompt and response, events,
  and the effective config snapshot.

Not in the UI on purpose: freezing a split for a new dataset (stays an explicit
script), editing or deleting results.
