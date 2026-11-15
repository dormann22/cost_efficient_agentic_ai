"""Graph nodes. Each is a plain `node(state, ctx) -> partial state` callable on its own."""

from agentprep.nodes.context import context_node
from agentprep.nodes.evaluator import evaluator_node
from agentprep.nodes.executor import executor_node
from agentprep.nodes.planner import planner_node

NODES = {
    "context": context_node,
    "planner": planner_node,
    "executor": executor_node,
    "evaluator": evaluator_node,
}

__all__ = ["NODES", "context_node", "evaluator_node", "executor_node", "planner_node"]
