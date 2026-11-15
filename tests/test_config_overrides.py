import pytest
from pydantic import ValidationError

from agentprep.config import apply_overrides, load_config


def test_override_sets_nested_values_parsed_as_yaml():
    raw = {"pipeline": {"nodes": ["a"]}, "context": {"sample_rows": 5}}
    out = apply_overrides(raw, ["pipeline.nodes=[context,executor]", "context.sample_rows=0"])
    assert out["pipeline"]["nodes"] == ["context", "executor"]
    assert out["context"]["sample_rows"] == 0
    assert raw["context"]["sample_rows"] == 5  # input not mutated


def test_unknown_node_is_rejected():
    with pytest.raises(ValidationError):
        load_config(overrides=["pipeline.nodes=[context,profiler]"])


def test_config_hash_changes_with_overrides():
    assert load_config().config_hash() != load_config(overrides=["context.sample_rows=0"]).config_hash()
