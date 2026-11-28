import pytest
from conftest import TOY_PLAN, make_toy_df

from agentprep.nodes.executor import execute_plan
from agentprep.config import REPO_ROOT
from agentprep.ops import OPS, PlanError
from agentprep.plan import Plan, load_plan

ALL_OPS = ["drop", "strip_whitespace", "replace_missing_sentinel", "impute", "encode", "scale"]
TRAIN = list(range(60))


def _run(steps, enabled=ALL_OPS):
    return execute_plan(make_toy_df(), Plan.model_validate({"steps": steps}), TRAIN, "label", enabled)


def test_toy_plan_produces_numeric_complete_features():
    out = _run(TOY_PLAN["steps"])
    features = out.drop(columns="label")
    assert features.select_dtypes(exclude="number").empty
    assert not features.isna().any().any()
    assert out.index.equals(make_toy_df().index)
    assert out["label"].equals(make_toy_df()["label"])


@pytest.mark.parametrize(
    "step",
    [
        {"op": "teleport", "columns": ["age"]},                          # unknown op
        {"op": "drop", "columns": ["label"]},                            # touches target
        {"op": "drop", "columns": ["nope"]},                             # missing column
        {"op": "drop", "columns": []},                                   # no columns
        {"op": "scale", "columns": ["age"], "params": {"method": "x"}},  # bad params
    ],
)
def test_invalid_steps_raise(step):
    with pytest.raises(PlanError):
        _run([step])


def test_disabled_op_is_rejected():
    with pytest.raises(PlanError, match="disabled"):
        _run([{"op": "impute", "columns": ["age"], "params": {"strategy": "median"}}], enabled=["drop"])


def test_column_created_by_earlier_step_is_usable():
    out = _run([
        {"op": "strip_whitespace", "columns": ["color"]},
        {"op": "encode", "columns": ["color"], "params": {"method": "onehot"}},
        {"op": "scale", "columns": ["color=red"], "params": {"method": "standard"}},
    ])
    assert out["color=red"].dtype.kind == "f"


@pytest.mark.parametrize("plan_file", sorted((REPO_ROOT / "plans").glob("*.json")), ids=lambda p: p.name)
def test_repo_plans_use_only_library_ops_with_valid_params(plan_file):
    """Fixed plans (floor, handmade reference) must be runnable by the executor as written."""
    plan = load_plan(plan_file)
    assert plan.steps
    for step in plan.steps:
        assert step.op in OPS, step.op
        OPS[step.op].params.model_validate(step.params)
