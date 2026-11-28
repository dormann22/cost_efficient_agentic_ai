from __future__ import annotations

import time
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from agentprep.config import Config, ModelCfg
from agentprep.run_log import RunLogger

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class BudgetExceeded(RuntimeError):
    """The run already spent `budget.max_usd_per_run`; no further calls are made."""


class LLMOutputError(RuntimeError):
    """The model answered, but not with JSON matching the requested schema."""


def _build_chat_model(model_cfg: ModelCfg) -> BaseChatModel:
    if model_cfg.provider == "openai":
        from langchain_openai import ChatOpenAI

        optional = {
            k: v
            for k, v in (("temperature", model_cfg.temperature), ("reasoning_effort", model_cfg.reasoning_effort))
            if v is not None
        }
        return ChatOpenAI(model=model_cfg.name, base_url=model_cfg.base_url, **optional)
    raise NotImplementedError(f"No backend for provider {model_cfg.provider!r}")


class LLMClient:
    """Single entry point for model calls: picks the model for a tier, enforces the
    run budget, logs one record per call (tokens, cached tokens, $, latency, full
    prompt + response) and validates the JSON answer against a pydantic schema.

    `chat_models` lets tests (or a later local backend) inject a model per tier.
    """

    def __init__(
        self,
        config: Config,
        run_logger: RunLogger,
        chat_models: dict[str, BaseChatModel] | None = None,
    ):
        self.config = config
        self.run_logger = run_logger
        self._chat_models = dict(chat_models or {})

    def _model_cfg(self, tier: str) -> ModelCfg:
        model_cfg = getattr(self.config.models, tier, None)
        if model_cfg is None:
            raise KeyError(f"No model configured for tier {tier!r}")
        return model_cfg

    def _chat_model(self, tier: str) -> BaseChatModel:
        if tier not in self._chat_models:
            self._chat_models[tier] = _build_chat_model(self._model_cfg(tier))
        return self._chat_models[tier]

    def _cost(
        self, model_name: str, input_tokens: int, cached: int, output_tokens: int, cache_write: int = 0
    ) -> float | None:
        """$ for one call. `input_tokens` includes cached and cache-written tokens;
        `output_tokens` includes hidden reasoning tokens (billed as output)."""
        price = self.config.cost.pricing.get(model_name)
        if price is None:
            return None
        cached_price = price.input_per_mtok if price.cached_input_per_mtok is None else price.cached_input_per_mtok
        write_price = price.input_per_mtok if price.cache_write_per_mtok is None else price.cache_write_per_mtok
        return (
            (input_tokens - cached - cache_write) / 1_000_000 * price.input_per_mtok
            + cached / 1_000_000 * cached_price
            + cache_write / 1_000_000 * write_price
            + output_tokens / 1_000_000 * price.output_per_mtok
        )

    def call_json(
        self,
        *,
        tier: str,
        node: str,
        subtask: str,
        system: str,
        user: str,
        schema: type[SchemaT],
        prompt_files: list[str] | None = None,
    ) -> SchemaT:
        budget = self.config.budget.max_usd_per_run
        if self.run_logger.total_cost_usd >= budget:
            raise BudgetExceeded(
                f"Run already spent ${self.run_logger.total_cost_usd:.4f} >= budget ${budget}"
            )

        model_cfg = self._model_cfg(tier)
        model = self._chat_model(tier)
        if model_cfg.provider == "openai":
            model = model.bind(response_format={"type": "json_object"})

        record = {
            "node": node,
            "subtask": subtask,
            "tier": tier,
            "model": model_cfg.name,
            "temperature": model_cfg.temperature,
            "reasoning_effort": model_cfg.reasoning_effort,
            "prompt_files": prompt_files or [],
            "prompt": {"system": system, "user": user},
        }

        start = time.perf_counter()
        try:
            response = model.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        except Exception as exc:
            self.run_logger.log_call(
                {**record, "latency_s": time.perf_counter() - start, "success": False,
                 "error": f"{type(exc).__name__}: {exc}", "input_tokens": 0,
                 "cached_input_tokens": 0, "cache_write_input_tokens": 0, "output_tokens": 0,
                 "reasoning_tokens": 0, "cost_usd": 0.0}
            )
            raise
        latency = time.perf_counter() - start

        usage = response.usage_metadata or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        input_details = usage.get("input_token_details") or {}
        cached = input_details.get("cache_read", 0) or 0
        cache_write = input_details.get("cache_creation", 0) or 0
        reasoning = (usage.get("output_token_details") or {}).get("reasoning", 0) or 0
        text = response.content if isinstance(response.content, str) else str(response.content)

        record.update(
            {
                "model_id_returned": (response.response_metadata or {}).get("model_name"),
                "input_tokens": input_tokens,
                "cached_input_tokens": cached,
                "cache_write_input_tokens": cache_write,
                "output_tokens": output_tokens,
                "reasoning_tokens": reasoning,  # part of output_tokens
                "cost_usd": self._cost(model_cfg.name, input_tokens, cached, output_tokens, cache_write),
                "latency_s": latency,
                "response": text,
            }
        )

        try:
            parsed = schema.model_validate_json(text)
        except ValidationError as exc:
            self.run_logger.log_call({**record, "success": False, "error": str(exc)})
            raise LLMOutputError(f"{node}/{subtask}: response does not match {schema.__name__}: {exc}") from exc

        self.run_logger.log_call({**record, "success": True})
        return parsed
