from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from langchain_core.language_models import BaseChatModel

from agentprep.config import Config
from agentprep.data import SplitManifest, load_raw_dataset, load_verified_split
from agentprep.llm import LLMClient
from agentprep.run_log import RunLogger


@dataclass
class RunContext:
    """Per-run dependencies handed to every node: config, logger, LLM client and
    cached access to the raw data + frozen split. Not part of the graph state (not
    serializable); nodes are `node(state, ctx) -> partial state`.
    """

    config: Config
    logger: RunLogger
    llm: LLMClient
    _raw: pd.DataFrame | None = field(default=None, repr=False)
    _split: SplitManifest | None = field(default=None, repr=False)

    @classmethod
    def create(
        cls,
        config: Config,
        label: str | None = None,
        chat_models: dict[str, BaseChatModel] | None = None,
        suite: dict | None = None,
    ) -> "RunContext":
        logger = RunLogger(config, label=label, suite=suite)
        return cls(config=config, logger=logger, llm=LLMClient(config, logger, chat_models))

    def raw_data(self) -> pd.DataFrame:
        if self._raw is None:
            self._raw = load_raw_dataset(self.config)
        return self._raw

    def split(self) -> SplitManifest:
        if self._split is None:
            self._split = load_verified_split(
                self.raw_data(), self.config.data.active, self.config.path("data_processed")
            )
        return self._split
