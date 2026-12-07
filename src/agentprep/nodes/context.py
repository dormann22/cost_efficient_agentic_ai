from __future__ import annotations

import csv
import io
import json

import math

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from agentprep.config import ContextCfg, DatasetCfg
from agentprep.runtime import RunContext
from agentprep.state import RunState


# Values that commonly stand for "missing" in raw files, compared after stripping
# whitespace and lower-casing (the same comparison `replace_missing_sentinel` makes).
SENTINELS = frozenset({"?", "", "na", "n/a", "nan", "null", "none", "unknown", "-", "--"})
TOP_K = 5  # most frequent values listed per text column


def _round(x: float) -> float | None:
    """4 significant digits: enough to plan with, fewer tokens. None for NaN/inf."""
    return float(f"{x:.4g}") if x is not None and math.isfinite(x) else None


def column_stats(s: pd.Series) -> dict:
    """Train-only summary of one column: missing share (NaN and sentinel tokens),
    cardinality, numeric range / mean / std / skew, or for text columns the top values,
    whether values carry stray whitespace and how many parse as numbers."""
    n = len(s)
    pct = lambda k: round(100 * k / n, 1) if n else 0.0  # noqa: E731
    stats: dict = {"missing_pct": pct(int(s.isna().sum()))}
    values = s.dropna()
    stats["n_unique"] = int(values.nunique())
    if is_numeric_dtype(s) and not is_bool_dtype(s):
        v = values.astype(float)
        if len(v):
            stats.update(min=_round(v.min()), max=_round(v.max()), mean=_round(v.mean()),
                         std=_round(v.std()), skew=_round(v.skew()))
        return {k: x for k, x in stats.items() if x is not None}

    text = values.astype(str)
    stripped = text.str.strip()
    sentinels = stripped[stripped.str.lower().isin(SENTINELS)].value_counts()
    if len(sentinels):
        stats["sentinels"] = {str(k): pct(int(c)) for k, c in sentinels.items()}
    if (text != stripped).any():
        stats["whitespace"] = True
    # float(): numpy scalars break the checkpointer's serializer (state must be plain Python).
    numeric_like = float(pd.to_numeric(stripped, errors="coerce").notna().mean()) if len(text) else 0.0
    if numeric_like >= 0.5:  # e.g. numbers stored as text with a few blanks
        stats["numeric_like_pct"] = round(100 * numeric_like, 1)
    stats["top"] = {str(k): pct(int(c)) for k, c in stripped.value_counts().head(TOP_K).items()}
    return stats


def build_context(
    df: pd.DataFrame,
    train_index: list[int],
    dataset_cfg: DatasetCfg,
    context_cfg: ContextCfg,
    seed: int,
) -> dict:
    """What the planner gets to see, built from TRAIN rows only.

    Phase 1 stand-in for the metadata profiler: schema, target labels, column
    statistics (`stats`, profiler-lite, M3) and k raw sample rows, each section
    switchable via `context.sections`. `stats` carries metadata only, no raw rows.
    """
    train = df.loc[train_index]
    context: dict = {}
    if "schema" in context_cfg.sections or "stats" in context_cfg.sections:
        # Row count is metadata: without `schema` / `stats` (e.g. the llm_baseline's
        # samples-only context) nothing but the sampled rows reaches the prompt.
        context["n_train_rows"] = len(train)
    if "schema" in context_cfg.sections:
        context["columns"] = [{"name": c, "dtype": str(train[c].dtype)} for c in train.columns]
    if "target" in context_cfg.sections:
        labels = train[dataset_cfg.target_column].dropna().unique()
        context["target"] = {
            "column": dataset_cfg.target_column,
            "classes": sorted(str(v) for v in labels),
        }
    if "stats" in context_cfg.sections:
        target = dataset_cfg.target_column
        balance = train[target].value_counts(normalize=True, dropna=False)
        context["stats"] = {
            "columns": {c: column_stats(train[c]) for c in train.columns if c != target},
            "target_balance": {str(k): round(100 * float(v), 1) for k, v in balance.items()},
        }
    if "samples" in context_cfg.sections and context_cfg.sample_rows > 0:
        sample = train.sample(n=min(context_cfg.sample_rows, len(train)), random_state=seed)
        context["sample_rows"] = json.loads(sample.to_json(orient="records"))
    return context


def format_context(context: dict, fmt: str = "text") -> str:
    """Serialize the context for the planner prompt. Same content in every format;
    only the token cost differs (measurement point M2).

    - text (default since 2026-11-28): one line per column, sample rows as CSV
      (~63 % fewer tokens than json_pretty on Adult).
    - json_compact: JSON without whitespace.
    - json_pretty: indented JSON (the format used until 2026-11-28).
    """
    if fmt == "json_pretty":
        return json.dumps(context, indent=2, ensure_ascii=False)
    if fmt == "json_compact":
        return json.dumps(context, separators=(",", ":"), ensure_ascii=False)
    if fmt != "text":
        raise ValueError(f"unknown context format {fmt!r}")

    lines = [f"n_train_rows: {context['n_train_rows']}"] if "n_train_rows" in context else []
    stats = context.get("stats") or {}
    balance = stats.get("target_balance")
    balance_text = ", ".join(f"{k!r} {v}%" for k, v in balance.items()) if balance else ""
    if "target" in context:
        # repr keeps leading/trailing spaces in labels visible (e.g. ' >50K')
        line = f"target: {context['target']['column']}, classes {context['target']['classes']}"
        lines.append(line + (f", balance {balance_text}" if balance_text else ""))
    elif balance_text:
        lines.append(f"target balance: {balance_text}")
    col_stats = stats.get("columns") or {}
    if "columns" in context or col_stats:
        # One line per column; with both sections, dtype and statistics share the line.
        dtypes = {c["name"]: c["dtype"] for c in context.get("columns", [])}
        names = list(dtypes) or list(col_stats)
        header = " | ".join(p for p, on in (("dtype", dtypes), ("statistics", col_stats)) if on)
        lines.append(f"columns (name: {header}):")
        for name in names:
            parts = [p for p in (dtypes.get(name), _stats_text(col_stats[name]) if name in col_stats else None) if p]
            lines.append(f"  {name}: {' | '.join(parts) if parts else 'target'}")
    rows = context.get("sample_rows")
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        lines.append(f"sample rows ({len(rows)}, CSV; missing = empty field):")
        lines.append(buf.getvalue().rstrip("\n"))
    return "\n".join(lines)


def _stats_text(st: dict) -> str:
    """Compact one-line rendering of `column_stats` for the text format."""
    parts = []
    if st["missing_pct"]:  # a zero share is left out: fewer tokens, same information
        parts.append(f"missing {st['missing_pct']}%")
    if st.get("sentinels"):
        parts.append("sentinel " + ", ".join(f"{k!r} {v}%" for k, v in st["sentinels"].items()))
    parts.append(f"unique {st['n_unique']}")
    if "min" in st:
        parts.append(f"range {st['min']:g}..{st['max']:g}, mean {st['mean']:g}, std {st.get('std', 0):g}, skew {st.get('skew', 0):g}")
    if st.get("whitespace"):
        parts.append("stray whitespace")
    if "numeric_like_pct" in st:
        parts.append(f"numeric-like {st['numeric_like_pct']}%")
    if st.get("top"):
        parts.append("top " + ", ".join(f"{k!r} {v}%" for k, v in st["top"].items()))
    return ", ".join(parts)


def context_node(state: RunState, ctx: RunContext) -> RunState:
    cfg = ctx.config
    context = build_context(
        ctx.raw_data(), ctx.split().train_index, cfg.active_dataset(), cfg.context, cfg.project.seed
    )
    return {"context": context}
