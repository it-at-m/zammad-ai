"""Agent module for Zammad AI, hosting the agentic loop that replaces the fixed triage → answer pipeline."""

from .context import AgentContext
from .middleware import build_loop_exit_middleware, build_submit_gate_middleware
from .prompts import RoutingPromptAssembler, RoutingPrompts
from .service import AgentService, PipelineResult
from .tools import SUBMIT_TOOL_NAMES, build_submit_tools

__all__: list[str] = [
    "AgentContext",
    "AgentService",
    "PipelineResult",
    "RoutingPromptAssembler",
    "RoutingPrompts",
    "SUBMIT_TOOL_NAMES",
    "build_loop_exit_middleware",
    "build_submit_gate_middleware",
    "build_submit_tools",
]
