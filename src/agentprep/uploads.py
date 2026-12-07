"""Datasets uploaded in the local UI: preview a CSV, then register it as a catalog entry
with a frozen split and an auto-generated floor plan, so the agent and the pure-LLM
baseline run on it exactly like on Adult.

Pure helpers (no RunContext): the FastAPI server only parses the request and calls
these. Files go to `<paths.data_raw>/uploads/` (gitignored), catalog entries to its
`catalog.yaml` (merged by `load_config`), floor plans to `<paths.plans>/uploads/`
(gitignored), so uploading never makes the git tree dirty.
"""

from __future__ import annotations

import csv
import io
import json
import re

import pandas as pd
import yaml
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from agentprep.config import UPLOADS_CATALOG, Config, DatasetCfg, uploads_dir
from agentprep.data import freeze_or_load_split

NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
MAX_TARGET_VALUES = 50  # distinct values listed per column in the preview
SEPARATORS = ",;\t|"


class UploadError(ValueError):
    """The upload can't be registered; the message says why (shown in the UI)."""


def decode(data: bytes) -> str:
    """UTF-8 (with or without BOM), falling back to Windows-1250 / Latin-1 for files
    saved by Excel. The stored copy is UTF-8; values are not changed."""
    for encoding in ("utf-8-sig", "cp1250", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UploadError("could not decode the file; save it as UTF-8 CSV")


def sniff_sep(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:65536], delimiters=SEPARATORS).delimiter
    except csv.Error:
        return ","


def read(text: str, sep: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep)
    except Exception as exc:  # pandas raises several parser error types
        raise UploadError(f"could not parse the CSV: {exc}") from exc
    if df.shape[1] < 2 or len(df) < 20:
        raise UploadError(f"need at least 2 columns and 20 rows, got {df.shape[1]} columns, {len(df)} rows")
    return df


def preview(data: bytes) -> dict:
    """What the upload form needs to pick a target and its positive class."""
    text = decode(data)
    sep = sniff_sep(text)
    df = read(text, sep)
    columns = []
    for c in df.columns:
        values = df[c].dropna().astype(str).str.strip().value_counts()
        columns.append({
            "name": str(c),
            "dtype": str(df[c].dtype),
            "n_unique": int(len(values)),
            "n_missing": int(df[c].isna().sum()),
            "values": [{"value": str(v), "count": int(n)} for v, n in values.head(MAX_TARGET_VALUES).items()],
        })
    return {"sep": sep, "n_rows": len(df), "columns": columns}


def make_floor_plan(df: pd.DataFrame, target: str) -> dict:
    """F1 floor for any dataset, like adult_floor_v1: the minimum that makes the data
    numeric and complete, no cleaning. Text / bool columns -> ordinal codes (missing ->
    -1); numeric columns with missing values -> median."""
    features = [c for c in df.columns if c != target]
    text = [c for c in features if is_bool_dtype(df[c]) or not is_numeric_dtype(df[c])]
    numeric_missing = [c for c in features if c not in text and df[c].isna().any()]
    steps = []
    if numeric_missing:
        steps.append({"op": "impute", "columns": numeric_missing, "params": {"strategy": "median"},
                      "rationale": "F1 floor: fill missing numbers so the evaluator accepts the frame"})
    if text:
        steps.append({"op": "encode", "columns": text, "params": {"method": "ordinal"},
                      "rationale": "F1 floor: integer codes for every text column, no cleaning"})
    return {"steps": steps}


def register(config: Config, name: str, data: bytes, target: str, positive_class: str,
             sep: str | None = None, test_size: float = 0.2) -> tuple[str, DatasetCfg]:
    """Save the file, add the catalog entry, freeze its split (stratified, project seed)
    and write its floor plan. Returns (name, dataset config). Raises UploadError."""
    if not NAME.match(name):
        raise UploadError("name: lowercase letters, digits and _, starting with a letter (max 40)")
    if name in config.data.catalog:
        raise UploadError(f"a dataset called {name!r} already exists")
    text = decode(data)
    sep = sep or sniff_sep(text)
    df = read(text, sep)
    if target not in df.columns:
        raise UploadError(f"target column {target!r} is not in the file")
    labels = df[target]
    if labels.isna().any():
        raise UploadError(f"target column {target!r} has {int(labels.isna().sum())} missing value(s)")
    counts = labels.astype(str).str.strip().value_counts()
    if len(counts) < 2:
        raise UploadError("the target needs at least two classes")
    if positive_class not in counts.index:
        raise UploadError(f"positive class {positive_class!r} is not a value of {target!r}")
    if counts.min() < 2:
        raise UploadError(f"every class needs at least 2 rows for a stratified split ({counts.idxmin()!r} has 1)")

    directory = uploads_dir(config.paths.data_raw)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.csv").write_text(text, encoding="utf-8", newline="")
    plans_dir = config.path("plans") / "uploads"
    plans_dir.mkdir(parents=True, exist_ok=True)
    floor_plan = f"uploads/{name}_floor_v1.json"
    (config.path("plans") / floor_plan).write_text(json.dumps(make_floor_plan(df, target), indent=2), encoding="utf-8")

    entry = {"target_column": target, "task": "classification", "positive_class": positive_class,
             "test_size": test_size, "file": f"uploads/{name}.csv", "sep": sep, "floor_plan": floor_plan}
    dataset_cfg = DatasetCfg(**entry)
    stored = pd.read_csv(directory / f"{name}.csv", sep=sep)  # exactly what load_raw_dataset will read
    freeze_or_load_split(stored, dataset_cfg, name, seed=config.project.seed, processed_dir=config.path("data_processed"))

    catalog_path = directory / UPLOADS_CATALOG
    catalog = yaml.safe_load(catalog_path.read_text(encoding="utf-8")) if catalog_path.exists() else {}
    catalog = catalog or {}
    catalog[name] = entry
    catalog_path.write_text(yaml.safe_dump(catalog, sort_keys=True, allow_unicode=True), encoding="utf-8")
    return name, dataset_cfg
