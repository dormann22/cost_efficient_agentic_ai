from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentprep.config import REPO_ROOT, Config
from agentprep.evaluation import EVALUATORS


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_state(ignore: list[Path] | None = None) -> dict[str, Any]:
    """Commit + dirty flag. A dirty tree means the run can't be reproduced from the hash alone.

    `ignore` paths (the logs dir) don't count: a run's own output must never mark the tree
    dirty (logs are gitignored now, this keeps the check safe either way). Only
    code/config/data changes do.
    """
    commit = _git("rev-parse", "HEAD")
    excludes = []
    for path in ignore or []:
        try:
            excludes.append(f":(exclude){Path(path).resolve().relative_to(REPO_ROOT).as_posix()}")
        except ValueError:
            pass  # outside the repo: can't affect git status anyway
    status = _git("status", "--porcelain", "--", ".", *excludes)
    return {"git_commit": commit, "git_dirty": bool(status) if status is not None else None}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class RunLogger:
    """Everything one run writes: `logs/runs/<run_id>/` holds `calls.jsonl` (one record
    per model call, full prompt + response), `events.jsonl` (node timings, fallbacks,
    errors), `run.json` (the per-run record) and run artifacts such as the processed
    data. `finish()` also appends the run record to the `logs/runs.jsonl` ledger.
    """

    def __init__(self, config: Config, label: str | None = None, run_id: str | None = None,
                 suite: dict | None = None):
        self.config = config
        self.suite = suite  # {"name", "version"} when the run is part of a test suite
        self.run_id = run_id or f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        self.label = label
        self.logs_dir = config.path("logs")
        self.run_dir = self.logs_dir / "runs" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.calls: list[dict] = []
        self.events: list[dict] = []
        self.started_at = now_iso()

    def artifact_path(self, name: str) -> Path:
        return self.run_dir / name

    def _append(self, filename: str, record: dict) -> None:
        with (self.run_dir / filename).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def log_call(self, record: dict) -> None:
        record = {"run_id": self.run_id, "call_id": f"{len(self.calls) + 1:03d}", "ts": now_iso(), **record}
        self.calls.append(record)
        self._append("calls.jsonl", record)

    def log_event(self, node: str, event: str, **fields: Any) -> None:
        record = {"run_id": self.run_id, "ts": now_iso(), "node": node, "event": event, **fields}
        self.events.append(record)
        self._append("events.jsonl", record)

    @property
    def total_cost_usd(self) -> float:
        return sum(c.get("cost_usd") or 0.0 for c in self.calls)

    def totals(self) -> dict[str, Any]:
        return {
            "llm_calls": len(self.calls),
            "input_tokens": sum(c.get("input_tokens", 0) for c in self.calls),
            "cached_input_tokens": sum(c.get("cached_input_tokens", 0) for c in self.calls),
            "cache_write_input_tokens": sum(c.get("cache_write_input_tokens", 0) for c in self.calls),
            "output_tokens": sum(c.get("output_tokens", 0) for c in self.calls),
            "reasoning_tokens": sum(c.get("reasoning_tokens", 0) for c in self.calls),
            "cost_usd": self.total_cost_usd,
            "llm_latency_s": sum(c.get("latency_s", 0.0) for c in self.calls),
        }

    def finish(self, final_state: dict, split_hash: str | None) -> dict:
        """Write the per-run record and append it to the ledger. Returns the record."""
        cfg = self.config
        node_latency = {
            e["node"]: e["latency_s"] for e in self.events if e["event"] == "node_done"
        }
        record = {
            "run_id": self.run_id,
            "label": self.label,
            "suite": self.suite,
            "started_at": self.started_at,
            "finished_at": now_iso(),
            **git_state(ignore=[self.logs_dir]),
            "config_hash": cfg.config_hash(),
            "seed": cfg.project.seed,
            "dataset": cfg.data.active,
            "split_hash": split_hash,
            "nodes": cfg.pipeline.nodes,
            "context_sections": cfg.context.sections if "context" in cfg.pipeline.nodes else [],
            "context_sample_rows": cfg.context.sample_rows,
            "context_format": cfg.context.format if "context" in cfg.pipeline.nodes else None,
            "ops_enabled": cfg.ops.enabled if cfg.ops else [],
            "models": {
                tier: {"name": m.name, "temperature": m.temperature, "reasoning_effort": m.reasoning_effort}
                for tier, m in (("big", cfg.models.big), ("small", cfg.models.small))
            },
            "plan_source": final_state.get("plan_source"),
            "plan_n_steps": len((final_state.get("plan") or {}).get("steps", [])),
            "plan": final_state.get("plan"),  # the plan that actually ran (planner or fixed file)
            "generated_code": final_state.get("generated_code"),  # llm_baseline only
            "status": "failed" if final_state.get("error") else "ok",
            "error": final_state.get("error"),
            "failed_node": final_state.get("failed_node"),
            "scores": final_state.get("scores"),
            "scores_by_evaluator": final_state.get("scores_by_evaluator"),
            "primary_evaluator": cfg.evaluation.primary,
            "evaluator_versions": {n: EVALUATORS[n].version for n in cfg.evaluation.evaluators},
            "totals": self.totals(),
            "node_latency_s": node_latency,
            "fallbacks": [e for e in self.events if e["event"] == "fallback"],
            "config": cfg.model_dump(mode="json"),
        }
        (self.run_dir / "run.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        with (self.logs_dir / "runs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        return record
