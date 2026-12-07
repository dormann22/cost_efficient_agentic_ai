from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

# Repo root = two levels up from this file (src/agentprep/config.py -> repo/)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"

class ProjectCfg(BaseModel):
    name: str
    seed: int


class PathsCfg(BaseModel):
    data_raw: str
    data_processed: str
    logs: str
    prompts: str = "prompts"
    plans: str = "plans"
    suites: str = "suites"  # test suites: versioned lists of configurations (suites/<name>.yaml)


class DatasetCfg(BaseModel):
    target_column: str
    task: str
    positive_class: str | int | None = None
    test_size: float = Field(gt=0, lt=1)
    source_url: str = ""
    # Generic CSV under paths.data_raw; datasets with a dedicated loader leave it unset.
    file: str | None = None
    sep: str = ","  # CSV field separator (uploaded files may use ';' or tabs)
    # Comparison levels for results (files under paths.plans): the floor plan, and per
    # evaluator the handmade reference that fits that model family (rf <-> tree plan,
    # logreg <-> plan with scaling). Display only; runs are unaffected.
    floor_plan: str | None = None
    reference_plans: dict[str, str] = {}

    @field_validator("reference_plans")
    @classmethod
    def _known_evaluators(cls, v: dict[str, str]) -> dict[str, str]:
        unknown = set(v) - set(EVALUATOR_NAMES)
        if unknown:
            raise ValueError(f"reference_plans for unknown evaluator(s) {sorted(unknown)}")
        return v

    @field_validator("task")
    @classmethod
    def _known_task(cls, v: str) -> str:
        allowed = {"classification", "regression"}
        if v not in allowed:
            raise ValueError(f"task must be one of {allowed}, got {v!r}")
        return v


class DataCfg(BaseModel):
    active: str
    catalog: dict[str, DatasetCfg]

    @field_validator("catalog")
    @classmethod
    def _non_empty(cls, v: dict) -> dict:
        if not v:
            raise ValueError("data.catalog must contain at least one dataset")
        return v


class ModelCfg(BaseModel):
    provider: str
    name: str
    # None = don't send it (provider default). Reasoning models (GPT-6 family) reject
    # anything but the default, so LLM sampling can't be made deterministic there.
    temperature: float | None = None
    # Reasoning models only: how much hidden reasoning the model may spend (billed as
    # output tokens). None = don't send it (provider default).
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh", "max"] | None = None
    base_url: str | None = None


class ModelsCfg(BaseModel):
    big: ModelCfg
    small: ModelCfg


class EvaluationCfg(BaseModel):
    # Downstream models that score every run (versions live next to their params in
    # evaluation.EVALUATORS and are logged per run). `primary` gives the headline
    # `scores`; the others land in `scores_by_evaluator`.
    evaluators: list[str] = ["rf"]
    primary: str = "rf"
    metric: str
    f1_average: str = "binary"

    @field_validator("evaluators")
    @classmethod
    def _known_evaluators(cls, v: list[str]) -> list[str]:
        unknown = set(v) - set(EVALUATOR_NAMES)
        if unknown or not v:
            raise ValueError(f"evaluators must be a non-empty subset of {EVALUATOR_NAMES}, got {v}")
        return v

    @model_validator(mode="after")
    def _primary_enabled(self) -> "EvaluationCfg":
        if self.primary not in self.evaluators:
            raise ValueError(f"evaluation.primary {self.primary!r} is not in evaluation.evaluators {self.evaluators}")
        return self


class PriceCfg(BaseModel):
    input_per_mtok: float
    output_per_mtok: float
    # Defaults to input_per_mtok when the provider gives no cache discount.
    cached_input_per_mtok: float | None = None
    # Price of input tokens written to the prompt cache (GPT-6 family: 1.25x input,
    # 30-minute retention). Defaults to input_per_mtok.
    cache_write_per_mtok: float | None = None


class CostCfg(BaseModel):
    pricing: dict[str, PriceCfg] = {}


class BudgetCfg(BaseModel):
    max_retries: int = Field(ge=0)
    max_usd_per_run: float = Field(gt=0)


NODE_ORDER = ("context", "planner", "llm_baseline", "executor", "evaluator")
# The agent's default pipeline. `llm_baseline` is the pure-LLM comparison point and
# never runs together with the agent's nodes (see Config._llm_baseline_is_isolated).
AGENT_NODES = ("context", "planner", "executor", "evaluator")
LLM_BASELINE_NODES = ("context", "llm_baseline", "evaluator")
# Must match agentprep.evaluation.EVALUATORS (kept here to avoid a circular import;
# a test checks they agree).
EVALUATOR_NAMES = ("rf", "logreg")


class PipelineCfg(BaseModel):
    nodes: list[str] = list(AGENT_NODES)
    fixed_plan: str | None = None
    checkpointer: str = "sqlite"

    @field_validator("nodes")
    @classmethod
    def _known_nodes(cls, v: list[str]) -> list[str]:
        unknown = set(v) - set(NODE_ORDER)
        if unknown:
            raise ValueError(f"unknown pipeline node(s) {sorted(unknown)}; known: {NODE_ORDER}")
        return v

    @field_validator("checkpointer")
    @classmethod
    def _known_checkpointer(cls, v: str) -> str:
        allowed = {"sqlite", "memory", "none"}
        if v not in allowed:
            raise ValueError(f"checkpointer must be one of {allowed}, got {v!r}")
        return v


class ContextCfg(BaseModel):
    sections: list[str] = ["schema", "target", "samples"]
    sample_rows: int = Field(default=5, ge=0)
    # How the context is serialized into the planner prompt (same content, different
    # token cost; M2). Default changed json_pretty -> text on 2026-11-28.
    format: Literal["text", "json_compact", "json_pretty"] = "text"

    @field_validator("sections")
    @classmethod
    def _known_sections(cls, v: list[str]) -> list[str]:
        unknown = set(v) - {"schema", "target", "stats", "samples"}
        if unknown:
            raise ValueError(f"unknown context section(s) {sorted(unknown)}")
        return v


class PlannerCfg(BaseModel):
    tier: str = "big"
    system_prompt: str
    user_prompt: str


class LLMBaselineCfg(BaseModel):
    """Pure-LLM baseline: raw train rows in, generated pandas code out (run in a
    subprocess harness). Only active when `llm_baseline` is in `pipeline.nodes`."""

    tier: str = "big"
    system_prompt: str
    user_prompt: str
    timeout_s: float = Field(default=300, gt=0)  # wall clock for running the generated code


class OpsCfg(BaseModel):
    enabled: list[str]


class Config(BaseModel):
    project: ProjectCfg
    paths: PathsCfg
    data: DataCfg
    models: ModelsCfg
    evaluation: EvaluationCfg
    cost: CostCfg
    budget: BudgetCfg
    pipeline: PipelineCfg = PipelineCfg()
    context: ContextCfg = ContextCfg()
    planner: PlannerCfg | None = None
    ops: OpsCfg | None = None
    llm_baseline: LLMBaselineCfg | None = None

    @model_validator(mode="after")
    def _llm_baseline_is_isolated(self) -> "Config":
        """The baseline must not borrow any technique under study: it runs only with the
        context node restricted to raw sample rows (no schema / target classes / stats)
        and the shared evaluator (decided 2026-12-06)."""
        nodes = self.pipeline.nodes
        if "llm_baseline" not in nodes:
            return self
        if set(nodes) != set(LLM_BASELINE_NODES):
            raise ValueError(f"llm_baseline runs only as pipeline.nodes={list(LLM_BASELINE_NODES)}, got {nodes}")
        if self.context.sections != ["samples"]:
            raise ValueError(f"llm_baseline needs context.sections=[samples] (raw rows only), got {self.context.sections}")
        if self.context.sample_rows < 1:
            raise ValueError("llm_baseline needs context.sample_rows >= 1")
        if self.llm_baseline is None:
            raise ValueError("llm_baseline is enabled but the config has no `llm_baseline` section")
        return self

    def active_dataset(self) -> DatasetCfg:
        """The dataset config selected by data.active."""
        name = self.data.active
        if name not in self.data.catalog:
            raise KeyError(
                f"data.active={name!r} is not in data.catalog "
                f"({list(self.data.catalog)})"
            )
        return self.data.catalog[name]

    def path(self, key: str) -> Path:
        """Resolve a configured relative path to an absolute Path under repo root."""
        rel = getattr(self.paths, key)
        return (REPO_ROOT / rel).resolve()

    def config_hash(self) -> str:
        """Stable hash of the effective config, recorded with every run."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def apply_overrides(raw: dict, overrides: list[str]) -> dict:
    """Apply `dotted.key=value` overrides (value parsed as YAML) to a raw config dict.

    Used by run scripts so ablations (`pipeline.nodes=[context,executor,evaluator]`,
    `context.sample_rows=0`) don't require editing config.yaml.
    """
    raw = copy.deepcopy(raw)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key.path=value")
        key, value = item.split("=", 1)
        parts = key.strip().split(".")
        node: dict[str, Any] = raw
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return raw


def load_config(path: str | Path = DEFAULT_CONFIG_PATH, overrides: list[str] | None = None) -> Config:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found at {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw = apply_overrides(raw, overrides or [])
    _merge_uploaded_datasets(raw)
    return Config(**raw)


UPLOADS_CATALOG = "catalog.yaml"


def uploads_dir(data_raw: str | Path) -> Path:
    """Where datasets uploaded in the UI live: `<paths.data_raw>/uploads/` (gitignored
    with the rest of the raw data), with their catalog entries in `catalog.yaml`."""
    return (REPO_ROOT / data_raw).resolve() / "uploads"


def _merge_uploaded_datasets(raw: dict) -> None:
    """Add uploaded datasets to `data.catalog`. config.yaml entries win on a name clash.
    The merged entries are part of the effective config, so they are snapshotted and
    hashed with every run like any other dataset."""
    path = uploads_dir(raw.get("paths", {}).get("data_raw", "data/raw")) / UPLOADS_CATALOG
    if not path.exists():
        return
    uploaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    catalog = raw.setdefault("data", {}).setdefault("catalog", {})
    for name, entry in uploaded.items():
        catalog.setdefault(name, entry)


if __name__ == "__main__":
    cfg = load_config()
    print(cfg.model_dump_json(indent=2))
