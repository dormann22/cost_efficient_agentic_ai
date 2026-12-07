"""Local HTTP API behind the React frontend (app/frontend).

The API never runs pipeline logic itself. A run started from the UI is a subprocess
of `scripts/run_linear.py` with `--set` overrides — exactly the command a user would
type — so it is identical to a run started from the shell, and its effective config
is snapshotted in the run log the same way. Results are read back from `logs/`.

Start (from the repo root):  python -m uvicorn app.backend.server:app --port 8000
Binds to localhost by default; there is no authentication, don't expose it.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from agentprep.config import DEFAULT_CONFIG_PATH, EVALUATOR_NAMES, NODE_ORDER, REPO_ROOT, Config, load_config
from agentprep.data import load_raw_dataset, load_split, load_verified_split
from agentprep.evaluation import EVALUATORS
from agentprep.nodes.context import build_context
from agentprep.nodes.llm_baseline import render_baseline_prompts
from agentprep.nodes.planner import render_prompts
from agentprep.ops import OPS
from agentprep.run_log import git_state
from agentprep.suites import list_suites, load_suite, resolve
from agentprep.uploads import UploadError
from agentprep.uploads import preview as preview_upload
from agentprep.uploads import register as register_upload

RUN_SCRIPT = REPO_ROOT / "scripts" / "run_linear.py"
SUITE_SCRIPT = REPO_ROOT / "scripts" / "run_suite.py"
FRONTEND_DIST = REPO_ROOT / "app" / "frontend" / "dist"

# Config keys the Run form edits; their current values are the form defaults.
EDITABLE_KEYS = (
    "data.active",
    "pipeline.nodes",
    "pipeline.fixed_plan",
    "context.sections",
    "context.sample_rows",
    "context.format",
    "planner.tier",
    "llm_baseline.tier",
    "models.big.name",
    "models.big.reasoning_effort",
    "models.small.name",
    "models.small.reasoning_effort",
    "ops.enabled",
    "evaluation.evaluators",
    "evaluation.primary",
)
CONTEXT_SECTIONS = ("schema", "target", "stats", "samples")
CONTEXT_FORMATS = ("text", "json_compact", "json_pretty")
REASONING_EFFORTS = (None, "none", "low", "medium", "high", "xhigh", "max")
# Output-token guess for the cost estimate when no earlier run of that model exists.
FALLBACK_OUTPUT_TOKENS = 600
RUN_LINE = re.compile(r"^\[(\d+)/(\d+)\] (\S+) (ok|failed)")
SUITE_STAGE_LINE = re.compile(r"^== \[(\d+)/(\d+)\] (\S+) x(\d+) ==$")  # run_suite.py: next configuration
RUN_ID = re.compile(r"^[\w-]+$")
MAX_JOB_LINES = 2000
MAX_UPLOAD_BYTES = 100_000_000


class RunRequest(BaseModel):
    overrides: dict[str, Any] = Field(default_factory=dict)  # dotted config key -> value
    label: str | None = None
    repeats: int = Field(default=1, ge=1, le=50)
    # Run a whole suite (suites/<name>.yaml) instead of one configuration: `overrides`
    # are then the base for every entry (e.g. data.active); label / repeats come from it.
    suite: str | None = None


@dataclass
class Job:
    id: str
    argv: list[str]
    command: str
    label: str | None
    repeats: int
    started_at: str
    process: subprocess.Popen | None = None
    status: str = "running"  # running | done | failed | stopped
    returncode: int | None = None
    lines: list[str] = field(default_factory=list)
    run_ids: list[str] = field(default_factory=list)
    suite: str | None = None
    stage: dict | None = None  # suite jobs: the configuration now running


    def public(self, logs_dir: Path, n_lines: int | None = None) -> dict:
        return {
            "id": self.id,
            "command": self.command,
            "label": self.label,
            "repeats": self.repeats,
            "started_at": self.started_at,
            "status": self.status,
            "returncode": self.returncode,
            "run_ids": self.run_ids,
            "suite": self.suite,
            "stage": self.stage,
            "lines": self.lines if n_lines is None else self.lines[-n_lines:],
            "live": _live_progress(logs_dir, self) if self.status == "running" else None,
        }


def _get(d: dict, dotted: str) -> Any:
    for part in dotted.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(part)
    return d


def to_override_args(overrides: dict[str, Any]) -> list[str]:
    """{"pipeline.nodes": ["executor"]} -> ['pipeline.nodes=["executor"]'] (JSON is valid YAML)."""
    return [f"{key}={json.dumps(value)}" for key, value in overrides.items()]


def _powershell_quote(arg: str) -> str:
    return arg if re.fullmatch(r"[\w./:=-]+", arg) else "'" + arg.replace("'", "''") + "'"


def display_command(args: list[str]) -> str:
    """The command as the user would type it in PowerShell from the repo root."""
    return "python " + " ".join(_powershell_quote(a) for a in args)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line being written right now
    return out


def _live_progress(logs_dir: Path, job: Job) -> dict | None:
    """The run currently in progress: newest run dir started after the job, not yet finished."""
    runs_dir = logs_dir / "runs"
    if not runs_dir.exists():
        return None
    candidates = [
        d for d in runs_dir.iterdir()
        if d.is_dir() and d.name not in job.run_ids and not (d / "run.json").exists()
        and datetime.fromtimestamp(d.stat().st_ctime, timezone.utc).isoformat() >= job.started_at
    ]
    if not candidates:
        return None
    current = max(candidates, key=lambda d: d.stat().st_ctime)
    events = _read_jsonl(current / "events.jsonl")
    last = events[-1] if events else None
    return {
        "run_id": current.name,
        "run_index": len(job.run_ids) + 1,
        "node": last.get("node") if last else None,
        "event": last.get("event") if last else None,
        "events": events,
    }


def run_role(plan_source: str | None, fixed_plan: str | None) -> str:
    """What a run stands for in the comparison: `agent` (LLM planner), `llm_baseline`
    (pure-LLM code-gen baseline), `floor` (a fixed
    plan whose file name contains "floor", e.g. adult_floor_v1.json), `reference` (any
    other fixed plan = handmade preprocessing) or `other` (no plan was executed)."""
    if plan_source == "planner":
        return "agent"
    if plan_source == "llm_baseline":
        return "llm_baseline"
    if plan_source == "fixed":
        return "floor" if "floor" in Path(fixed_plan or "").stem.lower() else "reference"
    return "other"


def summarize_run(r: dict) -> dict:
    """One row of the Results table. Tolerates records written by older code versions."""
    cfg = r.get("config") or {}
    nodes = r.get("nodes") or []
    fixed_plan = _get(cfg, "pipeline.fixed_plan") if r.get("plan_source") == "fixed" else None
    scores = r.get("scores_by_evaluator")
    if scores is None and r.get("scores"):
        scores = {r.get("primary_evaluator", "rf"): r["scores"]}
    planner_model = effort = None
    llm_node = "planner" if "planner" in nodes else "llm_baseline" if "llm_baseline" in nodes else None
    if llm_node:
        tier = _get(cfg, f"{llm_node}.tier") or "big"
        planner_model = _get(r, f"models.{tier}.name")
        effort = _get(r, f"models.{tier}.reasoning_effort")
    return {
        "run_id": r.get("run_id"),
        "label": r.get("label"),
        "started_at": r.get("started_at"),
        "status": r.get("status"),
        "failed_node": r.get("failed_node"),
        "error": r.get("error"),
        "dataset": r.get("dataset"),
        "nodes": nodes,
        "plan_source": r.get("plan_source"),
        "fixed_plan": fixed_plan,
        "role": run_role(r.get("plan_source"), fixed_plan),
        "plan_n_steps": r.get("plan_n_steps"),
        "context_sections": r.get("context_sections"),
        "context_format": r.get("context_format"),
        "context_sample_rows": r.get("context_sample_rows") if "samples" in (r.get("context_sections") or []) else None,
        "planner_model": planner_model,
        "reasoning_effort": effort,
        "primary_evaluator": r.get("primary_evaluator", "rf"),
        "scores": scores or {},
        "totals": r.get("totals") or {},
        "git_commit": r.get("git_commit"),
        "git_dirty": r.get("git_dirty"),
    }


def create_app(config_path: str | Path = DEFAULT_CONFIG_PATH, base_overrides: list[str] | None = None) -> FastAPI:
    """`base_overrides` are applied to every config load and passed to every run
    (tests point everything at a toy dataset this way)."""
    config_path = Path(config_path)
    base_overrides = list(base_overrides or [])
    jobs: dict[str, Job] = {}
    jobs_lock = threading.Lock()
    data_cache: dict[str, tuple[Any, Any]] = {}

    def config(overrides: dict[str, Any] | None = None) -> Config:
        try:
            return load_config(config_path, base_overrides + to_override_args(overrides or {}))
        except (ValidationError, KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def logs_dir() -> Path:
        return config().path("logs")

    def run_args(req: RunRequest) -> list[str]:
        if req.suite:
            args = [str(SUITE_SCRIPT.relative_to(REPO_ROOT).as_posix()), "--suite", req.suite]
        else:
            args = [str(RUN_SCRIPT.relative_to(REPO_ROOT).as_posix()), "--repeats", str(req.repeats)]
            if req.label:
                args += ["--label", req.label]
        if config_path.resolve() != DEFAULT_CONFIG_PATH.resolve():
            args += ["--config", str(config_path)]
        for override in base_overrides + to_override_args(req.overrides):
            args += ["--set", override]
        return args

    def resolved_suite(req: RunRequest):
        cfg = config(req.overrides)
        try:
            suite = load_suite(cfg, req.suite or "")
        except (FileNotFoundError, ValidationError) as exc:
            raise HTTPException(status_code=422 if isinstance(exc, ValidationError) else 404, detail=str(exc)) from exc
        return cfg, suite, resolve(suite, cfg)

    def raw_and_split(cfg: Config):
        name = cfg.data.active
        if name not in data_cache:
            df = load_raw_dataset(cfg)
            data_cache[name] = (df, load_verified_split(df, name, cfg.path("data_processed")))
        return data_cache[name]

    app = FastAPI(title="agentprep runner", docs_url="/api/docs", openapi_url="/api/openapi.json")

    @app.get("/api/options")
    def options() -> dict:
        cfg = config()
        datasets = []
        for name, ds in cfg.data.catalog.items():
            try:
                load_split(name, cfg.path("data_processed"))
                has_split = True
            except FileNotFoundError:
                has_split = False
            datasets.append({"name": name, "task": ds.task, "target_column": ds.target_column,
                             "has_frozen_split": has_split, "floor_plan": ds.floor_plan,
                             "reference_plans": ds.reference_plans})
        snapshot = cfg.model_dump(mode="json")
        return {
            "datasets": datasets,
            # Includes generated floor plans of uploaded datasets (uploads/<name>_floor_v1.json).
            "plans": sorted(p.relative_to(cfg.path("plans")).as_posix() for p in cfg.path("plans").rglob("*.json")),
            "ops": [{"name": n, "description": spec.description} for n, spec in OPS.items()],
            "evaluators": [{"name": n, "version": EVALUATORS[n].version} for n in EVALUATOR_NAMES],
            "node_order": list(NODE_ORDER),
            "context_sections": list(CONTEXT_SECTIONS),
            "context_formats": list(CONTEXT_FORMATS),
            "reasoning_efforts": list(REASONING_EFFORTS),
            "tiers": ["big", "small"],
            "priced_models": list(cfg.cost.pricing),
            "defaults": {key: _get(snapshot, key) for key in EDITABLE_KEYS},
            "budget_usd_per_run": cfg.budget.max_usd_per_run,
            "suites": [{"name": s.name, "version": s.version, "description": s.description}
                       for s in (load_suite(cfg, n) for n in list_suites(cfg))],
            "git": git_state(ignore=[cfg.path("logs")]),
        }

    async def _read_upload(file: UploadFile) -> bytes:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"file larger than {MAX_UPLOAD_BYTES // 1_000_000} MB")
        return data

    @app.post("/api/datasets/preview")
    async def dataset_preview(file: UploadFile = File(...)) -> dict:
        """Columns, separator and value counts, for picking the target in the form."""
        try:
            return preview_upload(await _read_upload(file))
        except UploadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/datasets", status_code=201)
    async def dataset_upload(file: UploadFile = File(...), name: str = Form(...), target_column: str = Form(...),
                             positive_class: str = Form(...), sep: str | None = Form(None)) -> dict:
        """Register an uploaded CSV: catalog entry, frozen split, generated floor plan."""
        cfg = config()
        try:
            name, ds = register_upload(cfg, name.strip(), await _read_upload(file), target_column, positive_class, sep)
        except UploadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"name": name, "target_column": ds.target_column, "positive_class": ds.positive_class,
                "floor_plan": ds.floor_plan}

    @app.post("/api/estimate")
    def estimate(req: RunRequest) -> dict:
        """Planner input tokens from the real rendered prompt; output tokens from the
        median of earlier runs with the same model (fallback constant). Cache-free price."""
        return {"command": display_command(run_args(req)), **estimate_config(config(req.overrides), req.repeats)}

    @app.post("/api/suites/{name}/estimate")
    def suite_estimate(name: str, req: RunRequest) -> dict:
        """What the suite would run on the chosen dataset: every entry with its repeats,
        skip reason and cost estimate (same method as /api/estimate), plus totals."""
        req = req.model_copy(update={"suite": name})
        cfg, suite, entries = resolved_suite(req)
        out, total_runs, total_cost, priced = [], 0, 0.0, True
        for e in entries:
            est = None
            if not e.skipped:
                est = estimate_config(config({**req.overrides, **e.overrides}), e.repeats)
                total_runs += e.repeats
                total_cost += est["cost_total_usd"]
                priced = priced and est["priced"]
            out.append({"label": e.label, "repeats": e.repeats, "skipped": e.skipped,
                        "overrides": e.overrides, "estimate": est})
        return {"name": suite.name, "version": suite.version, "description": suite.description,
                "dataset": cfg.data.active, "command": display_command(run_args(req)), "entries": out,
                "total_runs": total_runs, "cost_total_usd": total_cost, "priced": priced}

    def estimate_config(cfg: Config, repeats: int) -> dict:
        llm_node = next((n for n in ("planner", "llm_baseline") if n in cfg.pipeline.nodes), None)
        result = {"planner": llm_node is not None,
                  "input_tokens": 0, "output_tokens": 0, "output_tokens_source": None,
                  "cost_per_run_usd": 0.0, "cost_total_usd": 0.0, "model": None, "priced": True}
        if not result["planner"]:
            return result
        context = None
        if "context" in cfg.pipeline.nodes:
            try:
                df, split = raw_and_split(cfg)
            except (FileNotFoundError, RuntimeError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            context = build_context(df, split.train_index, cfg.active_dataset(), cfg.context, cfg.project.seed)
        if llm_node == "llm_baseline":
            system, user, _ = render_baseline_prompts(cfg, context)
        else:
            system, user, _ = render_prompts(SimpleNamespace(config=cfg), context)

        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        model_name = getattr(cfg.models, getattr(cfg, llm_node).tier).name
        role = "llm_baseline" if llm_node == "llm_baseline" else "agent"  # code vs plan: different lengths
        past = [r.get("totals", {}).get("output_tokens") for r in _read_jsonl(cfg.path("logs") / "runs.jsonl")
                if (sr := summarize_run(r))["planner_model"] == model_name and sr["role"] == role
                and r.get("totals", {}).get("output_tokens")]
        output_tokens = int(statistics.median(past)) if past else FALLBACK_OUTPUT_TOKENS
        price = cfg.cost.pricing.get(model_name)
        input_tokens = len(enc.encode(system)) + len(enc.encode(user))
        per_run = (input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok) / 1e6 if price else 0.0
        result.update({
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "output_tokens_source": f"median of {len(past)} earlier run(s)" if past else "default guess",
            "cost_per_run_usd": per_run,
            "cost_total_usd": per_run * repeats,
            "model": model_name,
            "priced": price is not None,
        })
        return result

    @app.post("/api/jobs", status_code=201)
    def start_job(req: RunRequest) -> dict:
        config(req.overrides)  # validate before spawning
        label, repeats = req.label, req.repeats
        if req.suite:
            _, suite, entries = resolved_suite(req)
            for e in entries:  # every entry must load before anything is spent
                if not e.skipped:
                    config({**req.overrides, **e.overrides})
            label, repeats = f"suite:{suite.name} v{suite.version}", sum(e.repeats for e in entries if not e.skipped)
            if not repeats:
                raise HTTPException(status_code=422, detail="every configuration of the suite is skipped on this dataset")
        with jobs_lock:
            if any(j.status == "running" for j in jobs.values()):
                raise HTTPException(status_code=409, detail="A job is already running; wait or stop it.")
            args = run_args(req)
            job = Job(id=uuid.uuid4().hex[:8], argv=[sys.executable, *args], command=display_command(args),
                      label=label, repeats=repeats, suite=req.suite,
                      started_at=datetime.now(timezone.utc).isoformat())
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            job.process = subprocess.Popen(job.argv, cwd=REPO_ROOT, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                           errors="replace", env=env)
            jobs[job.id] = job

        def pump() -> None:
            assert job.process and job.process.stdout
            for line in job.process.stdout:
                line = line.rstrip("\n")
                job.lines.append(line)
                del job.lines[:-MAX_JOB_LINES]
                if m := RUN_LINE.match(line):
                    job.run_ids.append(m.group(3))
                elif m := SUITE_STAGE_LINE.match(line):
                    job.stage = {"index": int(m.group(1)), "of": int(m.group(2)), "label": m.group(3),
                                 "repeats": int(m.group(4))}
            job.returncode = job.process.wait()
            if job.status == "running":
                job.status = "done" if job.returncode == 0 else "failed"

        threading.Thread(target=pump, daemon=True).start()
        return job.public(logs_dir())

    @app.get("/api/jobs")
    def list_jobs() -> list[dict]:
        ld = logs_dir()
        return [j.public(ld, n_lines=50) for j in sorted(jobs.values(), key=lambda j: j.started_at, reverse=True)]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="unknown job")
        return jobs[job_id].public(logs_dir())

    @app.delete("/api/jobs/{job_id}")
    def stop_job(job_id: str) -> dict:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job")
        if job.status == "running" and job.process:
            job.status = "stopped"
            job.process.terminate()
        return job.public(logs_dir())

    @app.get("/api/runs")
    def list_runs() -> list[dict]:
        return [summarize_run(r) for r in reversed(_read_jsonl(logs_dir() / "runs.jsonl"))]

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        if not RUN_ID.match(run_id):
            raise HTTPException(status_code=400, detail="bad run id")
        run_dir = logs_dir() / "runs" / run_id
        if not (run_dir / "run.json").exists():
            raise HTTPException(status_code=404, detail="unknown run")
        record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        calls = _read_jsonl(run_dir / "calls.jsonl")
        plan, plan_origin = record.get("plan"), "run record"
        if plan is None and record.get("plan_source") == "planner":
            planner_calls = [c for c in calls if c.get("node") == "planner" and c.get("success")]
            if planner_calls:
                try:
                    plan, plan_origin = json.loads(planner_calls[-1]["response"]), "planner response"
                except json.JSONDecodeError:
                    plan = None
        if plan is None and record.get("plan_source") == "fixed":
            name = _get(record.get("config") or {}, "pipeline.fixed_plan")
            path = config().path("plans") / (name or "")
            if name and path.exists():
                plan = json.loads(path.read_text(encoding="utf-8"))
                plan_origin = "plan file as it is now (older run: may differ from what ran)"
        return {
            "summary": summarize_run(record),
            "record": record,
            "plan": plan,
            "plan_origin": plan_origin if plan is not None else None,
            "generated_code": record.get("generated_code"),
            "calls": calls,
            "events": _read_jsonl(run_dir / "events.jsonl"),
        }

    if FRONTEND_DIST.exists():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    return app


app = create_app()
