"""Pure-LLM baseline node (the "base LLM" comparison point, decided 2026-12-06).

The model sees only raw train rows (the context node restricted to `samples`) and
writes pandas `fit` / `transform` code; no op library, no metadata, no plan. The code
runs in a separate process (`llm_baseline_harness.py`) with a timeout, `fit` on the
train rows only, `transform` on all rows. The result goes to the shared evaluator, so
the baseline is scored and logged exactly like the agent.

Generated code is executed only when this node is enabled in `pipeline.nodes` (the
config's explicit code-gen switch). It runs on the local machine: subprocess +
timeout + a scrubbed environment (no API keys), not a sandbox.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from string import Template

import pandas as pd
from pydantic import BaseModel, ConfigDict

from agentprep.config import Config
from agentprep.nodes.context import format_context
from agentprep.runtime import RunContext
from agentprep.state import RunState

HARNESS = Path(__file__).with_name("llm_baseline_harness.py")
_FENCE = re.compile(r"^\s*```(?:python)?\s*\n(.*?)\n?```\s*$", re.DOTALL)
_SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|OPENAI|ANTHROPIC", re.IGNORECASE)


class GeneratedCode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str


class BaselineCodeError(RuntimeError):
    """The generated code failed, timed out, or broke the output contract."""


def render_baseline_prompts(config: Config, context: dict) -> tuple[str, str, list[str]]:
    """Fill the versioned baseline prompt files. Returns (system, user, prompt file names)."""
    cfg = config.llm_baseline
    if cfg is None:
        raise ValueError("config needs an `llm_baseline` section")
    prompts_dir = config.path("prompts")
    system = (prompts_dir / cfg.system_prompt).read_text(encoding="utf-8")
    template = Template((prompts_dir / cfg.user_prompt).read_text(encoding="utf-8"))
    dataset_cfg = config.active_dataset()
    user = template.substitute(
        task=dataset_cfg.task,
        target_column=dataset_cfg.target_column,
        context=format_context(context, config.context.format),
    )
    return system, user, [cfg.system_prompt, cfg.user_prompt]


def extract_code(text: str) -> str:
    """The code string, without a markdown fence if the model wrapped it in one
    (formatting only; the code itself is never changed)."""
    match = _FENCE.match(text)
    return match.group(1) if match else text


def _scrubbed_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}


def run_generated_code(
    code: str,
    df: pd.DataFrame,
    train_index: list[int],
    target_column: str,
    workdir: Path,
    timeout_s: float,
) -> pd.DataFrame:
    """Run `code` in the harness process and check the output contract the executor
    also enforces (same rows and index, target untouched). Numeric / no-NaN checks are
    left to the evaluator, as for the agent. Raises BaselineCodeError."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "generated_code.py").write_text(code, encoding="utf-8")
    (workdir / "train_index.json").write_text(json.dumps([int(i) for i in train_index]), encoding="utf-8")
    df.to_parquet(workdir / "input.parquet")
    try:
        try:
            proc = subprocess.run(
                [sys.executable, str(HARNESS), str(workdir)],
                cwd=workdir,
                env=_scrubbed_env(),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise BaselineCodeError(f"generated code timed out after {timeout_s:g} s") from exc
        (workdir / "stderr.txt").write_text(proc.stderr or "", encoding="utf-8")
        if proc.returncode != 0:
            tail = "\n".join((proc.stderr or "").strip().splitlines()[-6:])
            raise BaselineCodeError(f"generated code failed (exit {proc.returncode}):\n{tail}")
        out = pd.read_parquet(workdir / "output.parquet")
    finally:
        (workdir / "input.parquet").unlink(missing_ok=True)  # a full copy of the raw data
        (workdir / "output.parquet").unlink(missing_ok=True)

    if not out.index.equals(df.index):
        raise BaselineCodeError(f"generated code changed the rows ({len(out)} rows out, {len(df)} in)")
    if target_column not in out.columns:
        raise BaselineCodeError(f"generated code dropped the target column {target_column!r}")
    if not out[target_column].equals(df[target_column]):
        raise BaselineCodeError(f"generated code changed the target column {target_column!r}")
    return out


def llm_baseline_node(state: RunState, ctx: RunContext) -> RunState:
    cfg = ctx.config
    context = state.get("context")
    if context is None:
        raise ValueError("llm_baseline needs the context node (sections=[samples]) for its raw rows")
    system, user, prompt_files = render_baseline_prompts(cfg, context)
    answer = ctx.llm.call_json(
        tier=cfg.llm_baseline.tier,
        node="llm_baseline",
        subtask="codegen",
        system=system,
        user=user,
        schema=GeneratedCode,
        prompt_files=prompt_files,
    )
    code = extract_code(answer.code)
    # Recorded before running, so a failing run still shows the code that failed.
    update: RunState = {"generated_code": code, "plan_source": "llm_baseline"}
    try:
        processed = run_generated_code(
            code,
            ctx.raw_data(),
            ctx.split().train_index,
            cfg.active_dataset().target_column,
            ctx.logger.artifact_path("llm_baseline"),
            cfg.llm_baseline.timeout_s,
        )
    except BaselineCodeError as exc:
        exc.state_update = update  # graph keeps the failing code in the run record
        raise
    path = ctx.logger.artifact_path("processed.parquet")
    processed.to_parquet(path)
    return {**update, "processed_ref": str(path)}
