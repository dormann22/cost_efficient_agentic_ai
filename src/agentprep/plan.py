from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict


class PlanStep(BaseModel):
    """One preprocessing step. `params` is validated per op by the op library."""

    model_config = ConfigDict(extra="forbid")

    op: str
    columns: list[str] = []
    params: dict[str, Any] = {}
    rationale: str = ""


class Plan(BaseModel):
    """The planner's output contract (strict JSON)."""

    model_config = ConfigDict(extra="forbid")

    steps: list[PlanStep]


def load_plan(path: str | Path) -> Plan:
    return Plan.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
