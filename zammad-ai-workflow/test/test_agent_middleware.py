"""Tests for the agentic loop middleware: submit gate and deterministic loop exit."""

from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from pydantic import Field

from app.agent.context import AgentContext
from app.agent.middleware import (
    SUBMIT_GATE_DUPLICATE,
    SUBMIT_GATE_REJECTION,
    build_loop_exit_middleware,
    build_submit_gate_middleware,
)
from app.agent.tools import build_submit_tools
from app.models.answer import AnswerCandidate
from app.settings.triage import Action, ActionTypes, Category

VALID_RESPONSE = "x" * 200
VALID_SUBJECT = "x" * 50


def make_context(**overrides: Any) -> AgentContext:
    """Build an AgentContext without validation for direct middleware invocation."""
    values: dict[str, Any] = {
        "qdrant_kb_client": SimpleNamespace(),
        "dlf_client": None,
    }
    values.update(overrides)
    return AgentContext.model_construct(**values)


def routed_context(action_type: ActionTypes = ActionTypes.AIAnswer) -> AgentContext:
    """Build a context that already passed routing, as `route_request` would leave it."""
    return make_context(
        category=Category(name="Ausweis"),
        action=Action(name="AI Answer", description="d", type=action_type),
    )


def make_request(tool_name: str, runtime: Any) -> ToolCallRequest:
    """Build a tool call request for the given tool name and runtime."""
    return ToolCallRequest(
        tool_call={"name": tool_name, "args": {}, "id": "call_1"},
        tool=None,
        state={"messages": []},
        runtime=runtime,
    )


def make_handler() -> tuple[Callable[[ToolCallRequest], Awaitable[ToolMessage]], list[ToolCallRequest]]:
    """Build an async handler recording its calls and returning a sentinel tool message."""
    calls: list[ToolCallRequest] = []

    async def handler(request: ToolCallRequest) -> ToolMessage:
        calls.append(request)
        return ToolMessage(content="tool ran", tool_call_id=request.tool_call["id"])

    return handler, calls


# --- Submit gate ---


@pytest.mark.asyncio
async def test_gate_passes_non_submit_tools_through() -> None:
    """Tool calls other than submit tools are executed untouched."""
    gate = build_submit_gate_middleware()
    handler, calls = make_handler()

    result = await gate.awrap_tool_call(
        make_request("search_knowledgebase", SimpleNamespace(context=make_context())),
        handler,
    )

    assert len(calls) == 1
    assert result.content == "tool ran"


@pytest.mark.asyncio
async def test_gate_rejects_submit_before_routing() -> None:
    """Submit calls without a routed category and action are short-circuited."""
    gate = build_submit_gate_middleware()
    handler, calls = make_handler()

    result = await gate.awrap_tool_call(
        make_request("submit_answer", SimpleNamespace(context=make_context())),
        handler,
    )

    assert calls == []
    assert result.content == SUBMIT_GATE_REJECTION
    assert result.tool_call_id == "call_1"


@pytest.mark.asyncio
async def test_gate_rejects_submit_without_context() -> None:
    """A missing runtime context is treated as unrouted and rejected."""
    gate = build_submit_gate_middleware()
    handler, calls = make_handler()

    result = await gate.awrap_tool_call(
        make_request("submit_triage", SimpleNamespace()),
        handler,
    )

    assert calls == []
    assert result.content == SUBMIT_GATE_REJECTION


@pytest.mark.asyncio
async def test_gate_allows_submit_after_routing() -> None:
    """Submit calls pass through once route_request resolved category and action."""
    gate = build_submit_gate_middleware()
    handler, calls = make_handler()

    result = await gate.awrap_tool_call(
        make_request("submit_answer", SimpleNamespace(context=routed_context())),
        handler,
    )

    assert len(calls) == 1
    assert result.content == "tool ran"


@pytest.mark.asyncio
async def test_gate_rejects_duplicate_submit() -> None:
    """A second submit after a stored result is rejected even when routing exists."""
    gate = build_submit_gate_middleware()
    handler, calls = make_handler()
    context = routed_context()
    context.submitted_answer = AnswerCandidate(response=VALID_RESPONSE, documents=[])

    result = await gate.awrap_tool_call(
        make_request("submit_no_answer", SimpleNamespace(context=context)),
        handler,
    )

    assert calls == []
    assert result.content == SUBMIT_GATE_DUPLICATE


@pytest.mark.asyncio
async def test_gate_rejects_duplicate_triage_submit() -> None:
    """A second submit after a triage submission is rejected as well."""
    gate = build_submit_gate_middleware()
    handler, calls = make_handler()
    context = routed_context()
    context.submitted_triage = True

    result = await gate.awrap_tool_call(
        make_request("submit_triage", SimpleNamespace(context=context)),
        handler,
    )

    assert calls == []
    assert result.content == SUBMIT_GATE_DUPLICATE


# --- Deterministic loop exit ---


@pytest.mark.asyncio
async def test_exit_jumps_after_answer_submit() -> None:
    """The loop ends after a submitted answer payload."""
    exit_middleware = build_loop_exit_middleware()
    context = routed_context()
    context.submitted_answer = AnswerCandidate(response=VALID_RESPONSE, documents=[])

    result = await exit_middleware.abefore_model({}, SimpleNamespace(context=context))

    assert result == {"jump_to": "end"}


@pytest.mark.asyncio
async def test_exit_jumps_after_triage_submit() -> None:
    """The loop ends after a triage submission."""
    exit_middleware = build_loop_exit_middleware()
    context = routed_context()
    context.submitted_triage = True

    result = await exit_middleware.abefore_model({}, SimpleNamespace(context=context))

    assert result == {"jump_to": "end"}


@pytest.mark.asyncio
async def test_exit_jumps_for_noaction() -> None:
    """A resolved NoAction action ends the loop without a submit call."""
    exit_middleware = build_loop_exit_middleware()

    result = await exit_middleware.abefore_model(
        {},
        SimpleNamespace(context=routed_context(action_type=ActionTypes.NoAction)),
    )

    assert result == {"jump_to": "end"}


@pytest.mark.asyncio
async def test_exit_jumps_for_static_answer() -> None:
    """A resolved StaticAnswer action ends the loop without a submit call."""
    exit_middleware = build_loop_exit_middleware()

    result = await exit_middleware.abefore_model(
        {},
        SimpleNamespace(context=routed_context(action_type=ActionTypes.StaticAnswer)),
    )

    assert result == {"jump_to": "end"}


@pytest.mark.asyncio
async def test_exit_continues_for_aianswer() -> None:
    """A resolved AIAnswer action keeps the loop running until a submit."""
    exit_middleware = build_loop_exit_middleware()

    result = await exit_middleware.abefore_model({}, SimpleNamespace(context=routed_context()))

    assert result is None


@pytest.mark.asyncio
async def test_exit_continues_before_routing() -> None:
    """Without routing the loop keeps running."""
    exit_middleware = build_loop_exit_middleware()

    result = await exit_middleware.abefore_model({}, SimpleNamespace(context=make_context()))

    assert result is None


@pytest.mark.asyncio
async def test_exit_continues_without_context() -> None:
    """A missing runtime context keeps the loop running."""
    exit_middleware = build_loop_exit_middleware()

    result = await exit_middleware.abefore_model({}, SimpleNamespace())

    assert result is None


# --- End-to-end through the agent graph ---


class ScriptedChatModel(GenericFakeChatModel):
    """Fake chat model that ignores tool binding, replays scripted messages, and counts model calls."""

    calls: list[int] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        """Return the model itself so the scripted messages stay in control."""
        del tools, kwargs
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        """Record one model call and return the next scripted message."""
        self.calls.append(len(self.calls) + 1)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


@tool("fake_route", description="Route stand-in for route_request.", parse_docstring=False, response_format="content")
async def fake_route(runtime: ToolRuntime[AgentContext], action_type: str = "AIAnswer") -> str:
    """Write a category and action into the context like route_request would."""
    runtime.context.category = Category(name="Ausweis")
    runtime.context.action = Action(name="AI Answer", description="d", type=ActionTypes(action_type))
    return "Routed."


def tool_call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    """Build a tool call dict for scripted AIMessages."""
    return {"name": name, "args": args, "id": call_id}


@pytest.mark.asyncio
async def test_loop_gates_then_submits_then_exits() -> None:
    """A scripted run: early submit is rejected, the active run searches, submit ends it without another model call."""
    route_calls: list[str] = []
    search_calls: list[str] = []

    @tool(
        "fake_route_counted",
        description="Route stand-in for route_request.",
        parse_docstring=False,
        response_format="content",
    )
    async def fake_route_counted(runtime: ToolRuntime[AgentContext], action_type: str = "AIAnswer") -> str:
        runtime.context.category = Category(name="Ausweis")
        runtime.context.action = Action(name="AI Answer", description="d", type=ActionTypes(action_type))
        route_calls.append(action_type)
        return "Routed."

    @tool("fake_search_counted", description="Search stand-in.", parse_docstring=False, response_format="content")
    async def fake_search_counted(runtime: ToolRuntime[AgentContext], query: str = "q") -> str:
        del runtime
        search_calls.append(query)
        return "docs"

    script = [
        AIMessage(content="", tool_calls=[tool_call("submit_answer", "c1", response="too early", documents=[])]),
        AIMessage(content="", tool_calls=[tool_call("fake_route_counted", "c2", action_type="AIAnswer")]),
        AIMessage(content="", tool_calls=[tool_call("fake_search_counted", "c3", query="still active")]),
        AIMessage(
            content="",
            tool_calls=[
                tool_call(
                    "submit_answer",
                    "c4",
                    response=VALID_RESPONSE,
                    documents=[],
                    subject=VALID_SUBJECT,
                )
            ],
        ),
        AIMessage(content="", tool_calls=[tool_call("fake_search_counted", "c5", query="should not run")]),
    ]
    context = make_context()
    model = ScriptedChatModel(messages=iter(script))
    agent = _build_test_agent(model, tools=[fake_route_counted, fake_search_counted])

    result = await agent.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, context=context)

    # Completed run: exactly four model calls (rejected submit, route, active
    # search, submit); the exit prevents the fifth model call entirely.
    assert len(model.calls) == 4
    assert route_calls == ["AIAnswer"]
    # Still-active phase: the search between routing and submit executed.
    assert search_calls == ["still active"]
    stored = context.submitted_answer
    assert isinstance(stored, AnswerCandidate)
    assert stored.response == VALID_RESPONSE
    rejections = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.content == SUBMIT_GATE_REJECTION
    ]
    assert len(rejections) == 1


@pytest.mark.asyncio
async def test_loop_serializes_concurrent_submits_of_one_message() -> None:
    """Two submit calls in one model message: the second is rejected as a duplicate."""
    route_calls: list[str] = []

    @tool(
        "fake_route_counted",
        description="Route stand-in for route_request.",
        parse_docstring=False,
        response_format="content",
    )
    async def fake_route_counted(runtime: ToolRuntime[AgentContext], action_type: str = "AIAnswer") -> str:
        runtime.context.category = Category(name="Ausweis")
        runtime.context.action = Action(name="AI Answer", description="d", type=ActionTypes(action_type))
        route_calls.append(action_type)
        return "Routed."

    script = [
        AIMessage(content="", tool_calls=[tool_call("fake_route_counted", "c1", action_type="AIAnswer")]),
        AIMessage(
            content="",
            tool_calls=[
                tool_call("submit_answer", "c2", response=VALID_RESPONSE, documents=[], subject=VALID_SUBJECT),
                tool_call(
                    "submit_answer",
                    "c3",
                    response=VALID_RESPONSE,
                    documents=[],
                    subject="y" * 50,
                ),
            ],
        ),
        AIMessage(content="", tool_calls=[tool_call("fake_route_counted", "c4", action_type="AIAnswer")]),
    ]
    context = make_context()
    model = ScriptedChatModel(messages=iter(script))
    agent = _build_test_agent(model, tools=[fake_route_counted])

    result = await agent.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, context=context)

    # Completed run: the exit prevents the third model call.
    assert len(model.calls) == 2
    assert route_calls == ["AIAnswer"]
    # Exactly one submit stored a terminal result, the concurrent twin was rejected.
    duplicates = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.content == SUBMIT_GATE_DUPLICATE
    ]
    assert len(duplicates) == 1
    stored = context.submitted_answer
    assert isinstance(stored, AnswerCandidate)


@pytest.mark.asyncio
async def test_loop_exits_on_non_aianswer_action() -> None:
    """After routing to NoAction the loop ends before the next model call or tool can run."""
    search_calls: list[str] = []

    @tool("fake_search_counted", description="Search stand-in.", parse_docstring=False, response_format="content")
    async def fake_search_counted(runtime: ToolRuntime[AgentContext], query: str = "q") -> str:
        del runtime
        search_calls.append(query)
        return "docs"

    script = [
        AIMessage(content="", tool_calls=[tool_call("fake_route", "c1", action_type="NoAction")]),
        AIMessage(content="", tool_calls=[tool_call("fake_search_counted", "c2", query="should not run")]),
    ]
    context = make_context()
    model = ScriptedChatModel(messages=iter(script))
    agent = _build_test_agent(model, tools=[fake_route, fake_search_counted])

    await agent.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, context=context)

    # Completed run: exactly one model call; the non-AIAnswer exit prevents the
    # second model call, so the scripted search tool call never executes.
    assert len(model.calls) == 1
    assert search_calls == []
    assert context.action is not None
    assert context.action.type == ActionTypes.NoAction


def _build_test_agent(model: ScriptedChatModel, tools: list) -> Any:
    """Build the loop agent with scripted model, submit tools, and loop middleware."""
    return create_agent(
        model=model,
        system_prompt="test loop",
        tools=[*tools, *build_submit_tools()],
        context_schema=AgentContext,
        middleware=[build_submit_gate_middleware(), build_loop_exit_middleware()],
    )
