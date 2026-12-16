"""Agent module for Zammad AI, hosting the agentic loop that replaces the fixed triage → answer pipeline."""

from .context import AgentContext
from .context_middleware import build_context_trimming_middleware, build_kb_context, build_knowledgebase_middleware
from .graph import (
    AgentGraphState,
    AnswerJudge,
    GuardrailEvaluator,
    build_agent_graph,
    build_agent_loop,
    build_triage_graph,
)
from .middleware import build_loop_exit_middleware, build_submit_gate_middleware, build_turn_budget_middleware
from .prompts import RoutingPromptAssembler, RoutingPrompts
from .routing import ROUTE_TOOL_NAME, ActionRuleResolver, RuleActionResolver, TicketCategorizer, build_route_tool
from .service import AgentService, PipelineResult
from .tools import SUBMIT_TOOL_NAMES, build_submit_tools

__all__: list[str] = [
    "AgentContext",
    "AgentGraphState",
    "AgentService",
    "ActionRuleResolver",
    "AnswerJudge",
    "GuardrailEvaluator",
    "PipelineResult",
    "ROUTE_TOOL_NAME",
    "RoutingPromptAssembler",
    "RoutingPrompts",
    "RuleActionResolver",
    "SUBMIT_TOOL_NAMES",
    "TicketCategorizer",
    "build_agent_graph",
    "build_agent_loop",
    "build_context_trimming_middleware",
    "build_kb_context",
    "build_knowledgebase_middleware",
    "build_loop_exit_middleware",
    "build_route_tool",
    "build_submit_gate_middleware",
    "build_submit_tools",
    "build_triage_graph",
    "build_turn_budget_middleware",
]
