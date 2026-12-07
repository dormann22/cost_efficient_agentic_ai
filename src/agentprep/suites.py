"""Test suites: named, versioned lists of configurations run in one go on one dataset
(`suites/<name>.yaml`, run by `scripts/run_suite.py` or the Run tab's "Full test").

A suite file is the record of which configurations belong in a comparison. Entries
are plain config overrides; dataset-specific values are placeholders resolved against
the active dataset's catalog entry, and an entry whose placeholder is missing for that
dataset is skipped with a reason instead of failing the whole suite.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from agentprep.config import Config, DatasetCfg

PLACEHOLDER = re.compile(r"\{([a-z_]+(?:\.[a-z_]+)?)\}")


class SuiteEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    repeats: int | None = Field(default=None, ge=1)
    set: dict[str, Any] = {}


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    version: int
    description: str = ""
    repeats: int = Field(default=5, ge=1)
    configs: list[SuiteEntry]


@dataclass
class ResolvedEntry:
    label: str
    repeats: int
    overrides: dict[str, Any]   # dotted key -> value, placeholders filled in
    skipped: str | None = None  # reason, when the dataset lacks a placeholder's value

    def override_args(self) -> list[str]:
        """As `--set key=value` strings (JSON values are valid YAML)."""
        return [f"{k}={json.dumps(v)}" for k, v in self.overrides.items()]


def list_suites(config: Config) -> list[str]:
    directory = config.path("suites")
    return sorted(p.stem for p in directory.glob("*.yaml")) if directory.exists() else []


def load_suite(config: Config, name: str) -> Suite:
    path = config.path("suites") / f"{name}.yaml"
    if not re.fullmatch(r"[\w-]+", name) or not path.exists():
        raise FileNotFoundError(f"no suite {name!r} under {config.path('suites')}")
    return Suite.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def _placeholder_value(dataset: DatasetCfg, key: str) -> Any:
    head, _, tail = key.partition(".")
    value = getattr(dataset, head, None)
    if tail:
        value = value.get(tail) if isinstance(value, dict) else None
    return value


def resolve(suite: Suite, config: Config) -> list[ResolvedEntry]:
    """Fill placeholders from the active dataset (`config.data.active`)."""
    dataset = config.active_dataset()
    out = []
    for entry in suite.configs:
        overrides, missing = {}, []
        for key, value in entry.set.items():
            if isinstance(value, str):
                for ph in PLACEHOLDER.findall(value):
                    filled = _placeholder_value(dataset, ph)
                    if filled is None:
                        missing.append(ph)
                    else:
                        value = value.replace("{" + ph + "}", str(filled))
            overrides[key] = value
        reason = f"dataset {config.data.active!r} has no {', '.join(missing)}" if missing else None
        out.append(ResolvedEntry(entry.label, entry.repeats or suite.repeats, overrides, reason))
    return out
