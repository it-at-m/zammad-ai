"""Middleware for the agentic loop: submit gating and deterministic loop exit.

Two middlewares wrap the loop around the model-decided core:

- The submit gate (`build_submit_gate_middleware`) intercepts `submit_*` tool calls
  and rejects them with an instructive `ToolMessage` until `route_request` has
  resolved a category and action in the `AgentContext`, and again once a result
  was submitted. The model sees the rejection and can self-correct.
- The loop exit (`build_loop_exit_middleware`) ends the run deterministically —
  independent of model behavior — when the resolved action type is not `AIAnswer`
  (`NoAction` / `StaticAnswer`), or right after a submit tool stored its payload.
"""

from collections.abc import Awaitable, Callable
from logging import Logger
from typing import Any

from langchain.agents.middleware import AgentState, after_model, wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest
from langgraph.runtime import Runtime

from app.agent.tools import SUBMIT_TOOL_NAMES
from app.settings.triage import ActionTypes
from app.utils.logging import getLogger

logger: Logger = getLogger("zammad-ai.agent.middleware")

SUBMIT_GATE_REJECTION = "Submit rejected: the request has not been routed yet. Call route_request first, then submit."
SUBMIT_GATE_DUPLICATE = "Submit rejected: a result has already been submitted for this run."


def build_submit_gate_middleware():
    """Create middleware that rejects submit tool calls until routing succeeded.

    The gate short-circuits `submit_answer`, `submit_no_answer`, and
    `submit_triage` calls without executing the tool when no category and action
    exist in the agent context yet, or when a result was already submitted. The
    returned instructive `ToolMessage` lets the model self-correct. All other
    tool calls pass through untouched.

    Returns:
        AgentMiddleware: Middleware wrapping every tool call of the loop.
    """

    @wrap_tool_call
    async def submit_gate_middleware(
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
    ) -> ToolMessage:
        """Reject submit calls without routing, and duplicate submits; pass everything else through.

        Parameters:
            request (ToolCallRequest): The pending tool call with name, args, and runtime.
            handler (Callable[[ToolCallRequest], Awaitable[ToolMessage]]): The wrapped tool execution.

        Returns:
            ToolMessage: The tool result, or an instructive rejection message.
        """
        tool_name: str = request.tool_call["name"]
        if tool_name not in SUBMIT_TOOL_NAMES:
            return await handler(request)

        context = getattr(request.runtime, "context", None)
        if getattr(context, "submitted_answer", None) is not None or getattr(context, "submitted_triage", False):
            logger.warning("Duplicate submit attempt blocked by the submit gate.")
            return ToolMessage(content=SUBMIT_GATE_DUPLICATE, tool_call_id=request.tool_call["id"])

        if getattr(context, "category", None) is None or getattr(context, "action", None) is None:
            logger.warning("Submit attempt before routing blocked by the submit gate.")
            return ToolMessage(content=SUBMIT_GATE_REJECTION, tool_call_id=request.tool_call["id"])

        return await handler(request)

    return submit_gate_middleware


def build_loop_exit_middleware():
    """Create middleware that ends the loop deterministically.

    The exit runs after every model call and jumps to the end of the agent graph
    when the run is finished without further model involvement:

    - a submit tool stored its payload (`submitted_answer` or `submitted_triage`),
      so the run is complete;
    - `route_request` resolved an action whose type is not `AIAnswer`
      (`NoAction` / `StaticAnswer`), which the downstream nodes handle
      deterministically without a submit call.

    Returns:
        AgentMiddleware: Middleware observing every model response of the loop.
    """

    @after_model(can_jump_to=["end"])
    async def loop_exit_middleware(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """Jump to the end when the run is deterministically finished.

        Parameters:
            state (AgentState): Current agent state.
            runtime (Runtime): Runtime whose context holds the loop progress.

        Returns:
            dict[str, Any] | None: State update with `jump_to: "end"`, or None to continue.
        """
        del state
        context = getattr(runtime, "context", None)
        if context is None:
            return None

        if getattr(context, "submitted_answer", None) is not None or getattr(context, "submitted_triage", False):
            logger.debug("Deterministic loop exit after submit.")
            return {"jump_to": "end"}

        action = getattr(context, "action", None)
        if action is not None and action.type != ActionTypes.AIAnswer:
            logger.debug("Deterministic loop exit for non-AIAnswer action.")
            return {"jump_to": "end"}

        return None

    return loop_exit_middleware


__all__: list[str] = [
    "SUBMIT_GATE_DUPLICATE",
    "SUBMIT_GATE_REJECTION",
    "build_loop_exit_middleware",
    "build_submit_gate_middleware",
]
