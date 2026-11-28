import json

import numpy as np
import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from agentprep.config import REPO_ROOT, Config, load_config
from agentprep.data import freeze_or_load_split, load_raw_dataset

TOY_PLAN = {
    "steps": [
        {"op": "strip_whitespace", "columns": ["color"]},
        {"op": "replace_missing_sentinel", "columns": ["color"], "params": {"values": ["?"]}},
        {"op": "impute", "columns": ["color"], "params": {"strategy": "most_frequent"}},
        {"op": "impute", "columns": ["age"], "params": {"strategy": "median"}},
        {"op": "drop", "columns": ["id"]},
        {"op": "encode", "columns": ["color"], "params": {"method": "onehot"}},
    ]
}


def make_toy_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    age = rng.integers(18, 80, n).astype(float)
    age[::10] = np.nan
    return pd.DataFrame(
        {
            "id": range(n),
            "age": age,
            "color": rng.choice([" red", " blue", " ?"], n),
            "label": np.where(np.nan_to_num(age, nan=50) > 45, "yes", "no"),
        }
    )


def toy_overrides(tmp_path) -> list[str]:
    """Config overrides pointing everything at the toy dataset under tmp_path."""
    return [
        f"paths.data_raw={(tmp_path / 'raw').as_posix()}",
        f"paths.data_processed={(tmp_path / 'processed').as_posix()}",
        f"paths.logs={(tmp_path / 'logs').as_posix()}",
        f"paths.plans={(tmp_path / 'plans').as_posix()}",
        f"paths.prompts={(REPO_ROOT / 'prompts').as_posix()}",
        "data.active=toy",
        "data.catalog.toy={target_column: label, task: classification, "
        "positive_class: 'yes', test_size: 0.25, file: toy.csv}",
        "pipeline.fixed_plan=toy_plan.json",
        "pipeline.checkpointer=memory",
    ]


@pytest.fixture
def toy_config(tmp_path) -> Config:
    """Config pointing at a toy CSV dataset with a frozen split, everything under tmp_path."""
    (tmp_path / "raw").mkdir()
    (tmp_path / "plans").mkdir()
    make_toy_df().to_csv(tmp_path / "raw" / "toy.csv", index=False)
    (tmp_path / "plans" / "toy_plan.json").write_text(json.dumps(TOY_PLAN), encoding="utf-8")

    config = load_config(overrides=toy_overrides(tmp_path))
    df = load_raw_dataset(config)
    freeze_or_load_split(
        df, config.active_dataset(), "toy", seed=42, processed_dir=config.path("data_processed")
    )
    return config


def fake_llm(
    *responses: str,
    input_tokens: int = 1000,
    cached: int = 0,
    output_tokens: int = 100,
    cache_write: int = 0,
    reasoning: int = 0,
):
    """Chat models per tier whose 'big' model answers with `responses` in order, with token usage."""
    messages = [
        AIMessage(
            content=text,
            usage_metadata={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "input_token_details": {"cache_read": cached, "cache_creation": cache_write},
                "output_token_details": {"reasoning": reasoning},
            },
            response_metadata={"model_name": "fake-model"},
        )
        for text in responses
    ]
    return {"big": GenericFakeChatModel(messages=iter(messages))}
