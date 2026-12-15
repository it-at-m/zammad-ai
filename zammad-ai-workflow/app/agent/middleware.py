"""Middleware for the agentic loop: submit gating, loop exit, and turn budget.

Three middlewares wrap the loop around the model-decided core:

- The submit gate (`build_submit_gate_middleware`) intercepts `submit_*` tool calls
  and rejects them with an instructive `ToolMessage` until `route_request` has
  resolved a category and action in the `AgentContext`, and again once a result
  was submitted. The model sees the rejection and can self-correct. Each run's
  submit check and tool execution are serialized with the run's `_submit_lock`,
  because the tool node executes concurrent tool calls of one model message via
  `asyncio.gather`; the lock is released on validation failure so a corrected
  submission can proceed.
- The loop exit (`build_loop_exit_middleware`) runs before every model call and
  ends the run deterministically, independent of model behavior, when the
  resolved action type is not `AIAnswer` (`NoAction` / `StaticAnswer`), or when a
  submit tool has stored its payload. Checking before the model call means a
  submitted run exits without another model call.
- The turn budget (`build_turn_budget_middleware`) counts every model call in the
  run's context and ends the loop deterministically once
  `pipeline.max_agent_turns` calls were made; the count survives repair
  re-entries into the loop subgraph because it lives in the context.
"""

from collections.abc import Awaitable, Callable
from logging import Logger
from typing import Any

from langchain.agents.middleware import AgentState, before_model, wrap_tool_call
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

    The check and the awaited tool execution of every submit call run while
    holding the run's `_submit_lock`, so concurrent submit calls of one model
    message cannot both pass before a terminal result is stored. The lock is
    released when the handler returns an error result (e.g. schema validation
    failure) or raises, so a corrected submission can proceed.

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
        lock = getattr(context, "_submit_lock", None)
        if lock is not None:
            async with lock:
                return await _guarded_submit(request, handler, context)
        return await _guarded_submit(request, handler, context)

    return submit_gate_middleware


async def _guarded_submit(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
    context: Any,
) -> ToolMessage:
    """Run the gate checks for one submit call and execute the tool when allowed.

    Parameters:
        request (ToolCallRequest): The pending submit tool call.
        handler (Callable[[ToolCallRequest], Awaitable[ToolMessage]]): The wrapped tool execution.
        context (Any): The run's agent context holding the routing and submit state.

    Returns:
        ToolMessage: The tool result, or an instructive rejection message.
    """
    if getattr(context, "submitted_answer", None) is not None or getattr(context, "submitted_triage", False):
        logger.warning("Duplicate submit attempt blocked by the submit gate.")
        return ToolMessage(content=SUBMIT_GATE_DUPLICATE, tool_call_id=request.tool_call["id"])

    if getattr(context, "category", None) is None or getattr(context, "action", None) is None:
        logger.warning("Submit attempt before routing blocked by the submit gate.")
        return ToolMessage(content=SUBMIT_GATE_REJECTION, tool_call_id=request.tool_call["id"])

    return await handler(request)


def build_loop_exit_middleware():
    """Create middleware that ends the loop deterministically.

    The exit runs before every model call and jumps to the end of the agent
    graph when the run is finished without further model involvement:

    - a submit tool stored its payload (`submitted_answer` or `submitted_triage`),
      so the run is complete and exits before another model call;
    - `route_request` resolved an action whose type is not `AIAnswer`
      (`NoAction` / `StaticAnswer`), which the downstream nodes handle
      deterministically without a submit call.

    Runs with an unsubmitted `AIAnswer` action stay active: the check returns
    None and the model call proceeds.

    Returns:
        AgentMiddleware: Middleware observing the loop before every model call.
    """

    @before_model(can_jump_to=["end"])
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


def build_turn_budget_middleware(max_agent_turns: int):
    """Create middleware that enforces the model-turn budget of a run.

    The count lives in the run's `AgentContext` (`agent_turns`), so the budget
    spans repair re-entries into the loop subgraph. Before every model call the
    middleware checks the budget: when `max_agent_turns` model calls were already
    made, the loop ends deterministically without another model call. The judge
    node downstream maps the unsubmitted exhausted run to the `NoAnswerPossible`
    path.

    Parameters:
        max_agent_turns (int): Maximum number of model calls per run (`pipeline.max_agent_turns`).

    Returns:
        AgentMiddleware: Middleware observing the loop before every model call.
    """

    @before_model(can_jump_to=["end"])
    async def turn_budget_middleware(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """End the loop when the turn budget is exhausted.

        Parameters:
            state (AgentState): Current agent state.
            runtime (Runtime): Runtime whose context holds the turn counter.

        Returns:
            dict[str, Any] | None: State update with `jump_to: "end"`, or None to continue.
        """
        del state
        context = getattr(runtime, "context", None)
        if context is None:
            return None
        if getattr(context, "agent_turns", 0) >= max_agent_turns:
            logger.warning("Agent turn budget exhausted; ending the loop deterministically.")
            return {"jump_to": "end"}
        context.agent_turns += 1
        return None

    return turn_budget_middleware


__all__: list[str] = [
    "SUBMIT_GATE_DUPLICATE",
    "SUBMIT_GATE_REJECTION",
    "build_loop_exit_middleware",
    "build_submit_gate_middleware",
    "build_turn_budget_middleware",
]
