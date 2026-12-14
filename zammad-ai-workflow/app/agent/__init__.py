"""Agent module for Zammad AI, hosting the agentic loop that replaces the fixed triage → answer pipeline."""

from .context import AgentContext
from .prompts import RoutingPromptAssembler, RoutingPrompts
from .service import AgentService, PipelineResult

__all__: list[str] = [
    "AgentContext",
    "AgentService",
    "PipelineResult",
    "RoutingPromptAssembler",
    "RoutingPrompts",
]
