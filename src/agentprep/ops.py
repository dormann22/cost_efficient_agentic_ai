"""The fixed op library. The executor runs only these; the planner is told only about
the enabled ones (`ops.enabled` in config).

Every op is `fit(train_df, columns, params) -> transform`: whatever it learns (fill
values, categories, scaling stats, quantiles, bin edges) comes from the train rows it is
given, and the returned `transform(df) -> df` is then applied to all rows. Transforms
never mutate their input and never drop rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

Transform = Callable[[pd.DataFrame], pd.DataFrame]


class PlanError(ValueError):
    """The plan can't be executed as written (unknown op, bad column, bad params, ...)."""


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class OpSpec:
    name: str
    description: str
    params: type[_Params]
    fit: Callable[[pd.DataFrame, list[str], _Params], Transform]


OPS: dict[str, OpSpec] = {}


def _register(name: str, description: str, params: type[_Params] = _Params):
    def decorator(fit):
        OPS[name] = OpSpec(name=name, description=description, params=params, fit=fit)
        return fit

    return decorator


def _is_text(s: pd.Series) -> bool:
    return pd.api.types.is_string_dtype(s) or s.dtype == object


def _require_numeric(train: pd.DataFrame, columns: list[str], op: str) -> None:
    bad = [c for c in columns if not pd.api.types.is_numeric_dtype(train[c])]
    if bad:
        raise PlanError(f"{op} needs numeric columns, got non-numeric {bad}")


# --- column selection / cleaning -------------------------------------------------


@_register("drop", "Remove columns entirely (e.g. identifiers, leakage, useless).")
def _drop(train, columns, params):
    return lambda df: df.drop(columns=columns)


@_register("strip_whitespace", "Strip leading/trailing whitespace from text values.")
def _strip(train, columns, params):
    def transform(df):
        out = df.copy()
        for c in columns:
            if _is_text(out[c]):
                out[c] = out[c].str.strip()
        return out

    return transform


class SentinelParams(_Params):
    values: list[str | int | float] = ["?"]


@_register(
    "replace_missing_sentinel",
    "Turn placeholder values meaning 'missing' (compared after stripping whitespace) into NaN.",
    SentinelParams,
)
def _sentinel(train, columns, params: SentinelParams):
    values = {str(v).strip() for v in params.values}

    def transform(df):
        out = df.copy()
        for c in columns:
            s = out[c]
            out[c] = s.mask(s.notna() & s.astype(str).str.strip().isin(values))
        return out

    return transform


class CastParams(_Params):
    dtype: Literal["numeric", "string"]


@_register("cast", "Convert column type; numeric conversion turns unparseable values into NaN.", CastParams)
def _cast(train, columns, params: CastParams):
    def transform(df):
        out = df.copy()
        for c in columns:
            s = out[c]
            if params.dtype == "numeric":
                out[c] = pd.to_numeric(s.str.strip() if _is_text(s) else s, errors="coerce")
            else:
                out[c] = s.astype("string")
        return out

    return transform


class DatetimeParams(_Params):
    features: list[Literal["year", "month", "day", "dayofweek", "hour"]] = [
        "year", "month", "day", "dayofweek",
    ]


@_register(
    "parse_datetime",
    "Parse dates and replace the column with numeric parts named <column>_<part>.",
    DatetimeParams,
)
def _datetime(train, columns, params: DatetimeParams):
    def transform(df):
        out = df.copy()
        for c in columns:
            parsed = pd.to_datetime(out[c], errors="coerce")
            for feature in params.features:
                out[f"{c}_{feature}"] = getattr(parsed.dt, feature).astype(float)
            out = out.drop(columns=c)
        return out

    return transform


# --- missing values ---------------------------------------------------------------


class ImputeParams(_Params):
    strategy: Literal["mean", "median", "most_frequent", "constant"]
    fill_value: str | int | float | None = None


@_register("impute", "Fill missing values with a statistic learned on train rows.", ImputeParams)
def _impute(train, columns, params: ImputeParams):
    if params.strategy in ("mean", "median"):
        _require_numeric(train, columns, f"impute/{params.strategy}")
    if params.strategy == "constant" and params.fill_value is None:
        raise PlanError("impute/constant needs params.fill_value")

    fill: dict[str, object] = {}
    for c in columns:
        if params.strategy == "mean":
            fill[c] = train[c].mean()
        elif params.strategy == "median":
            fill[c] = train[c].median()
        elif params.strategy == "most_frequent":
            mode = train[c].mode(dropna=True)
            if mode.empty:
                raise PlanError(f"impute/most_frequent: column {c!r} is all missing on train")
            fill[c] = mode.iloc[0]
        else:
            fill[c] = params.fill_value

    def transform(df):
        out = df.copy()
        for c, value in fill.items():
            out[c] = out[c].fillna(value)
        return out

    return transform


# --- encoding ---------------------------------------------------------------------


class EncodeParams(_Params):
    method: Literal["onehot", "ordinal"]
    max_categories: int = Field(default=20, ge=1)


@_register(
    "encode",
    "Encode categorical columns as numbers. onehot: one 0/1 column per train category "
    "(<column>=<value>, top max_categories by frequency, the rest in <column>=__other__); "
    "ordinal: integer codes by sorted train category, unseen/missing = -1.",
    EncodeParams,
)
def _encode(train, columns, params: EncodeParams):
    categories: dict[str, list] = {}
    has_other: dict[str, bool] = {}
    for c in columns:
        counts = train[c].value_counts(dropna=True)
        if params.method == "onehot":
            categories[c] = list(counts.index[: params.max_categories])
            has_other[c] = len(counts) > params.max_categories
        else:
            categories[c] = sorted(counts.index, key=str)

    def transform(df):
        out = df
        for c in columns:
            s = out[c]
            cats = categories[c]
            if params.method == "ordinal":
                mapping = {cat: i for i, cat in enumerate(cats)}
                encoded = s.map(mapping).fillna(-1).astype(int)
                out = out.assign(**{c: encoded})
                continue
            new = {f"{c}={str(cat).strip()}": (s == cat).astype(int) for cat in cats}
            if has_other[c]:
                new[f"{c}=__other__"] = (s.notna() & ~s.isin(cats)).astype(int)
            position = out.columns.get_loc(c)
            out = out.drop(columns=c)
            for offset, (name, values) in enumerate(new.items()):
                out.insert(position + offset, name, values)
        return out

    return transform


# --- numeric transforms -----------------------------------------------------------


class ScaleParams(_Params):
    method: Literal["standard", "minmax", "robust"]


_SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


@_register("scale", "Scale numeric columns with statistics learned on train rows.", ScaleParams)
def _scale(train, columns, params: ScaleParams):
    _require_numeric(train, columns, "scale")
    scaler = _SCALERS[params.method]().fit(train[columns])

    def transform(df):
        out = df.copy()
        out[columns] = scaler.transform(df[columns])
        return out

    return transform


class ClipParams(_Params):
    lower_quantile: float = Field(default=0.01, ge=0, le=1)
    upper_quantile: float = Field(default=0.99, ge=0, le=1)


@_register("clip_outliers", "Clip numeric values to train-set quantiles.", ClipParams)
def _clip(train, columns, params: ClipParams):
    _require_numeric(train, columns, "clip_outliers")
    lower = train[columns].quantile(params.lower_quantile)
    upper = train[columns].quantile(params.upper_quantile)

    def transform(df):
        out = df.copy()
        for c in columns:
            out[c] = out[c].clip(lower[c], upper[c])
        return out

    return transform


@_register("log_transform", "Sign-preserving log: sign(x) * log(1 + |x|), for skewed numeric columns.")
def _log(train, columns, params):
    _require_numeric(train, columns, "log_transform")

    def transform(df):
        out = df.copy()
        for c in columns:
            out[c] = np.sign(out[c]) * np.log1p(np.abs(out[c]))
        return out

    return transform


class BinParams(_Params):
    n_bins: int = Field(default=5, ge=2)
    strategy: Literal["quantile", "uniform"] = "quantile"


@_register("bin", "Replace numeric values by their bin number (bin edges learned on train).", BinParams)
def _bin(train, columns, params: BinParams):
    _require_numeric(train, columns, "bin")
    edges: dict[str, np.ndarray] = {}
    for c in columns:
        s = train[c].dropna()
        if params.strategy == "quantile":
            e = np.unique(s.quantile(np.linspace(0, 1, params.n_bins + 1)).to_numpy())
        else:
            e = np.linspace(s.min(), s.max(), params.n_bins + 1)
        if len(e) < 2:
            raise PlanError(f"bin: column {c!r} has too few distinct train values to bin")
        e = e.astype(float)
        e[0], e[-1] = -np.inf, np.inf
        edges[c] = e

    def transform(df):
        out = df.copy()
        for c in columns:
            out[c] = pd.cut(out[c], edges[c], labels=False, include_lowest=True).astype(float)
        return out

    return transform


def describe_ops(enabled: list[str]) -> str:
    """Op reference for the planner prompt: only enabled ops, with their params."""
    lines = []
    for name in enabled:
        spec = OPS[name]
        props = spec.params.model_json_schema().get("properties", {})
        params = []
        for pname, prop in props.items():
            if "enum" in prop:
                allowed = " | ".join(map(str, prop["enum"]))
            elif "anyOf" in prop:
                allowed = " | ".join(a.get("type", "value") for a in prop["anyOf"])
            elif prop.get("type") == "array":
                items = prop.get("items", {})
                allowed = f"list of {' | '.join(items['enum']) if 'enum' in items else 'values'}"
            else:
                allowed = prop.get("type", "value")
            default = f", default {prop['default']!r}" if "default" in prop else ", required"
            params.append(f"{pname} ({allowed}{default})")
        param_text = "; ".join(params) if params else "none"
        lines.append(f"- {name}: {spec.description} Params: {param_text}.")
    return "\n".join(lines)
