import numpy as np
import pandas as pd
import pytest

from agentprep.ops import OPS, PlanError, describe_ops


def _fit_apply(op, df, train_index, columns, **params):
    spec = OPS[op]
    return spec.fit(df.loc[train_index], columns, spec.params.model_validate(params))(df)


def test_impute_uses_train_statistics_only():
    df = pd.DataFrame({"x": [1.0, 3.0, np.nan, 1000.0]})
    out = _fit_apply("impute", df, [0, 1, 2], ["x"], strategy="median")
    assert out.loc[2, "x"] == 2.0  # median of train (1, 3), not influenced by row 3


def test_scale_fits_on_train_only():
    df = pd.DataFrame({"x": [0.0, 10.0, 1000.0]})
    out = _fit_apply("scale", df, [0, 1], ["x"], method="minmax")
    assert out["x"].tolist() == [0.0, 1.0, 100.0]


def test_onehot_uses_train_categories_and_other_bucket():
    df = pd.DataFrame({"c": ["a", "a", "b", "c", "z", None]})
    out = _fit_apply("encode", df, [0, 1, 2, 3], ["c"], method="onehot", max_categories=2)
    assert list(out.columns) == ["c=a", "c=b", "c=__other__"]
    assert out.loc[4].tolist() == [0, 0, 1]  # unseen value -> other
    assert out.loc[5].tolist() == [0, 0, 0]  # missing -> all zeros


def test_ordinal_unseen_is_minus_one():
    df = pd.DataFrame({"c": ["b", "a", "zzz"]})
    out = _fit_apply("encode", df, [0, 1], ["c"], method="ordinal")
    assert out["c"].tolist() == [1, 0, -1]


def test_sentinel_matches_after_strip():
    df = pd.DataFrame({"c": [" ?", "x", "?"]})
    out = _fit_apply("replace_missing_sentinel", df, [0, 1, 2], ["c"], values=["?"])
    assert out["c"].isna().tolist() == [True, False, True]


def test_numeric_ops_reject_text_columns():
    df = pd.DataFrame({"c": ["a", "b"]})
    with pytest.raises(PlanError):
        _fit_apply("scale", df, [0, 1], ["c"], method="standard")


def test_bin_edges_from_train_cover_all_rows():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, -50.0, 50.0]})
    out = _fit_apply("bin", df, [0, 1, 2, 3], ["x"], n_bins=2)
    assert out["x"].notna().all()


def test_transforms_do_not_mutate_input():
    df = pd.DataFrame({"x": [1.0, np.nan]})
    _fit_apply("impute", df, [0], ["x"], strategy="mean")
    assert df["x"].isna().sum() == 1


def test_describe_ops_lists_only_enabled():
    text = describe_ops(["drop", "scale"])
    assert "- drop:" in text and "- scale:" in text and "impute" not in text
