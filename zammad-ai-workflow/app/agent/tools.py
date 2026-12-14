"""Submit tools for the agentic loop.

The submit tools are the only way for the agent to hand over a finished result.
They validate the model-authored payload against the shared response schemas and
write it into the `AgentContext`, which transports it out of the loop: the
deterministic loop-exit middleware ends the run right after a submit, and the
facade consumes the payload from the context.

The submit gate middleware (`app.agent.middleware`) rejects submit calls until
`route_request` has resolved a category and action, and rejects duplicate submits.
"""

from logging import Logger

from langchain.tools import BaseTool, ToolRuntime, tool

from app.agent.context import AgentContext
from app.models.answer import AnswerCandidate, DocumentDict, NoAnswerPossible
from app.utils.logging import getLogger

logger: Logger = getLogger("zammad-ai.agent.tools")

SUBMIT_TOOL_NAMES: frozenset[str] = frozenset({"submit_answer", "submit_no_answer", "submit_triage"})


def _enable_expected_tool_failures(submit_tool: BaseTool) -> BaseTool:
    """Return a submit tool configured to surface validation failures back to the agent."""
    submit_tool.handle_tool_error = True
    return submit_tool


@tool(
    "submit_answer",
    description=(
        "Submit the final answer for the ticket. Only call this after route_request "
        "succeeded and the gathered information supports a complete answer."
    ),
    args_schema=AnswerCandidate,
    parse_docstring=False,
    response_format="content",
)
async def submit_answer(
    runtime: ToolRuntime[AgentContext],
    response: str,
    documents: list[DocumentDict],
    subject: str | None = None,
    auto_publish: bool = True,
) -> str:
    """Validate and store the final answer payload in the agent context.

    Parameters:
        runtime (ToolRuntime[AgentContext]): Tool runtime whose context receives the payload.
        response (str): Final answer text for the user.
        documents (list[DocumentDict]): Documents supporting the answer.
        subject (str | None): Subject line for the answer.
        auto_publish (bool): Whether the answer may be auto-published after judging.

    Returns:
        str: Confirmation message shown to the agent.

    Raises:
        ValidationError: If the payload does not satisfy the `AnswerCandidate` schema;
            surfaced back to the agent as a tool error so it can correct the payload.
    """
    payload = AnswerCandidate(
        subject=subject,
        response=response,
        documents=documents,
        auto_publish=auto_publish,
    )
    runtime.context.submitted_answer = payload
    logger.debug("Answer submitted by the agent.")
    return "Answer submitted."


@tool(
    "submit_no_answer",
    description=(
        "Submit that no answer can be given based on the available information and "
        "rules. Only call this after route_request succeeded."
    ),
    args_schema=NoAnswerPossible,
    parse_docstring=False,
    response_format="content",
)
async def submit_no_answer(runtime: ToolRuntime[AgentContext], reasoning: str) -> str:
    """Validate and store the no-answer payload in the agent context.

    Parameters:
        runtime (ToolRuntime[AgentContext]): Tool runtime whose context receives the payload.
        reasoning (str): Explanation why no answer can be given.

    Returns:
        str: Confirmation message shown to the agent.

    Raises:
        ValidationError: If the payload does not satisfy the `NoAnswerPossible` schema;
            surfaced back to the agent as a tool error so it can correct the payload.
    """
    payload = NoAnswerPossible(reasoning=reasoning)
    runtime.context.submitted_answer = payload
    logger.debug("No-answer submitted by the agent.")
    return "No-answer submitted."


@tool(
    "submit_triage",
    description=("Confirm the routing decision and finish the run. Only call this after route_request succeeded."),
    parse_docstring=False,
    response_format="content",
)
async def submit_triage(runtime: ToolRuntime[AgentContext], note: str | None = None) -> str:
    """Signal that the routing decision is final and store an optional note.

    Parameters:
        runtime (ToolRuntime[AgentContext]): Tool runtime whose context receives the signal.
        note (str | None): Optional note carried alongside the routing decision.

    Returns:
        str: Confirmation message shown to the agent.
    """
    runtime.context.submitted_triage = True
    runtime.context.submitted_triage_note = note
    logger.debug("Triage submitted by the agent.")
    return "Triage submitted."


def build_submit_tools() -> list[BaseTool]:
    """Build the submit tools with validation failures surfaced back to the agent.

    Returns:
        list[BaseTool]: The `submit_answer`, `submit_no_answer`, and `submit_triage`
            tools, configured to surface expected failures to the model.
    """
    return [
        _enable_expected_tool_failures(submit_answer),
        _enable_expected_tool_failures(submit_no_answer),
        _enable_expected_tool_failures(submit_triage),
    ]


__all__: list[str] = [
    "SUBMIT_TOOL_NAMES",
    "build_submit_tools",
    "submit_answer",
    "submit_no_answer",
    "submit_triage",
]
