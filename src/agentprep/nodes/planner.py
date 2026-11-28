from __future__ import annotations

from string import Template

from agentprep.nodes.context import format_context
from agentprep.ops import describe_ops
from agentprep.plan import Plan
from agentprep.runtime import RunContext
from agentprep.state import RunState

NO_CONTEXT = "(no dataset context provided)"


def render_prompts(ctx: RunContext, context: dict | None) -> tuple[str, str, list[str]]:
    """Fill the versioned prompt files. Returns (system, user, prompt file names)."""
    cfg = ctx.config
    if cfg.planner is None or cfg.ops is None:
        raise ValueError("config needs `planner` and `ops` sections to run the planner")
    prompts_dir = cfg.path("prompts")
    system = (prompts_dir / cfg.planner.system_prompt).read_text(encoding="utf-8")
    user_template = Template((prompts_dir / cfg.planner.user_prompt).read_text(encoding="utf-8"))
    dataset_cfg = cfg.active_dataset()
    user = user_template.substitute(
        task=dataset_cfg.task,
        target_column=dataset_cfg.target_column,
        context=format_context(context, cfg.context.format) if context else NO_CONTEXT,
        ops=describe_ops(cfg.ops.enabled),
    )
    return system, user, [cfg.planner.system_prompt, cfg.planner.user_prompt]


def planner_node(state: RunState, ctx: RunContext) -> RunState:
    context = state.get("context")
    if context is None:
        ctx.logger.log_event("planner", "fallback", reason="context node disabled; planning without context")
    system, user, prompt_files = render_prompts(ctx, context)
    plan = ctx.llm.call_json(
        tier=ctx.config.planner.tier,
        node="planner",
        subtask="plan",
        system=system,
        user=user,
        schema=Plan,
        prompt_files=prompt_files,
    )
    return {"plan": plan.model_dump(), "plan_source": "planner"}
