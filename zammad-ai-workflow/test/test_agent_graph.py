"""Integration tests for the agentic graph assembly."""

from types import SimpleNamespace
from typing import Any

import pytest
from langchain.messages import AIMessage, HumanMessage
from pydantic import Field

from app.agent.graph import build_agent_graph, build_agent_loop, build_triage_graph
from app.agent.routing import ROUTE_TOOL_NAME, build_route_tool
from app.agent.tools import build_submit_tools, submit_triage
from app.errors import GuardrailBlockedError, GuardrailEvaluationError, TriageCategoryWrongError, TriageError
from app.models.answer import AnswerCandidate, JudgeResult, NoAnswerPossible, StaticAnswer
from app.settings.triage import Action, ActionTypes
from test.test_agent_route import (
    CATEGORIES,
    NO_ACTION,
    NO_CATEGORY,
    USER_TEXT,
    VALID_RESPONSE,
    VALID_SUBJECT,
    FakeAssembler,
    FakeGenAIHandler,
    FakeResolver,
    ScriptedChatModel,
    categorization,
    make_context,
    tool_call,
)
from test.test_agent_route import (
    build_tool as build_route_tool_with_fakes,
)

GRAPH_CONFIG: dict[str, Any] = {"recursion_limit": 60}

STATIC_ACTION = Action(name="Static Reply", description="d", type=ActionTypes.StaticAnswer, answer="STATIC ANSWER TEXT")
STATIC_ACTIONS_BY_NAME: dict[str, Action] = {"Static Reply": STATIC_ACTION}

REPAIR_PROMPT = (
    "Please improve the answer.\n"
    "Question: {question}\nCategory: {category}\nAnswer: {answer}\n"
    "Judgment: {judgment_reasoning}\nInstructions: {repair_instructions}"
)


class FakeGuardrails:
    """Fake guardrail service scripting evaluation outcomes."""

    def __init__(self, input_results: list[Any], response_results: list[Any] | None = None) -> None:
        """Initialize with scripted results (booleans or exceptions) per call."""
        self.input_results = list(input_results)
        self.response_results = list(response_results or [])
        self.input_calls: list[str] = []
        self.response_calls: list[str] = []
        self.settings = SimpleNamespace(enabled=True, block_on_high_risk=True)

    async def evaluate(self, text: str, toxicity_labels: Any = None, jailbreak_labels: Any = None) -> bool:
        """Record the input evaluation and return the next scripted result."""
        self.input_calls.append(text)
        result = self.input_results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def evaluate_response(self, text: str, response: str, toxicity_labels: Any = None) -> bool:
        """Record the response evaluation and return the next scripted result."""
        self.response_calls.append(response)
        result = self.response_results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeJudge:
    """Fake judge handler scripting structured judgments."""

    def __init__(self, results: list[JudgeResult]) -> None:
        """Initialize with the scripted judgment sequence."""
        self.results = list(results)
        self.calls: list[tuple[str, str]] = []

    async def judge_answer(self, question: str, answer: str, session_id: str | None = None) -> JudgeResult:
        """Record the invocation and return the next scripted judgment."""
        self.calls.append((question, answer))
        return self.results.pop(0)


class ToolRecordingModel(ScriptedChatModel):
    """Scripted model that additionally records the tool names it was bound to."""

    bound_tools: list[str] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ToolRecordingModel":
        """Record the bound tool names and keep the scripted messages in control."""
        self.bound_tools = [getattr(bound_tool, "name", str(bound_tool)) for bound_tool in tools]
        return self


def make_format_answer(calls: list[AnswerCandidate]) -> Any:
    """Build a format chain fake that marks the response and subject as formatted."""

    async def format_answer(candidate: AnswerCandidate, session_id: str | None = None) -> AnswerCandidate:
        """Record the invocation and return the marked-up candidate."""
        calls.append(candidate)
        subject = f"FORMATTED: {candidate.subject}" if candidate.subject else None
        return candidate.model_copy(update={"response": f"FORMATTED: {candidate.response}", "subject": subject})

    return format_answer


def make_kb_builder(calls: list[int], context_text: str = "KB CONTEXT") -> Any:
    """Build a knowledge-base context builder fake returning a fixed context."""

    async def kb_context_builder(runtime: Any, query_model: Any, messages: Any) -> str:
        """Record the invocation and return the fixed context text."""
        calls.append(1)
        return context_text

    return kb_context_builder


def build_loop(model: Any, tools: list[Any], *, max_turns: int = 10, include_knowledgebase: bool = True) -> Any:
    """Build the loop subgraph wired to the scripted model and the given tools."""
    return build_agent_loop(
        model=model,
        system_prompt="loop system prompt",
        tools=tools,
        query_model=model,
        context_window_tokens=8000,
        reserved_output_tokens=1000,
        overhead_tokens=100,
        chars_per_token=3.0,
        law_ids_by_tool_name=None,
        max_agent_turns=max_turns,
        include_knowledgebase=include_knowledgebase,
    )


def build_graph(
    loop: Any,
    guardrails: FakeGuardrails,
    judge: FakeJudge | None,
    kb_calls: list[int],
    format_calls: list[AnswerCandidate],
    *,
    max_repairs: int = 1,
    max_turns: int = 10,
    ai_answer_disclaimer: str | None = None,
) -> Any:
    """Build the full agent graph wired to the given fakes."""
    return build_agent_graph(
        loop=loop,
        guardrail_service=guardrails,
        kb_context_builder=make_kb_builder(kb_calls),
        query_model=loop,
        judge_handler=judge,
        repair_prompt=REPAIR_PROMPT,
        max_repairs=max_repairs,
        max_agent_turns=max_turns,
        format_answer=make_format_answer(format_calls),
        ai_answer_disclaimer=ai_answer_disclaimer,
        zammad_base_url="https://zammad.example",
        knowledge_base_id="kb-1",
    )


def submit_answer_call(call_id: str, response: str) -> dict[str, Any]:
    """Build a submit_answer tool call with an empty document list."""
    return tool_call("submit_answer", call_id, response=response, documents=[], subject=VALID_SUBJECT)


@pytest.mark.asyncio
async def test_graph_happy_path_ai_answer_formats_and_publishes() -> None:
    """A routed AIAnswer run submits an answer that passes judge, format, and response guardrails."""
    handler = FakeGenAIHandler([categorization("Ausweis")])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    model = ScriptedChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")]),
                AIMessage(
                    content="",
                    tool_calls=[
                        tool_call(
                            "submit_answer",
                            "c2",
                            response=VALID_RESPONSE,
                            documents=[{"title": "KB Article", "id": 5}],
                            subject=VALID_SUBJECT,
                        )
                    ],
                ),
            ]
        )
    )
    guardrails = FakeGuardrails(input_results=[True], response_results=[True])
    judge = FakeJudge([JudgeResult(passed=True, reasoning="good")])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]),
        guardrails,
        judge,
        kb_calls,
        format_calls,
        ai_answer_disclaimer="AI DISCLAIMER",
    )
    context = make_context()

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context
    )

    stored = context.submitted_answer
    assert isinstance(stored, AnswerCandidate)
    assert stored.response == f"AI DISCLAIMER\n\nFORMATTED: {VALID_RESPONSE}"
    assert stored.subject == f"FORMATTED: {VALID_SUBJECT}"
    assert stored.auto_publish is True
    assert stored.documents[0].url == "https://zammad.example#knowledge_base/kb-1/locale/de-de/answer/5"
    assert judge.calls == [(USER_TEXT, VALID_RESPONSE)]
    assert len(format_calls) == 1
    assert len(guardrails.response_calls) == 1
    assert kb_calls == [1]
    assert context.knowledgebase_context == "KB CONTEXT"
    assert context.agent_turns == 2
    assert model.calls == [1, 2]
    assert result["input_guardrails"] == "passed"
    assert result["kb_seed"] == "KB CONTEXT"
    assert result["judge_outcome"] == "judgment passed"
    assert result["formatted_answer"] == f"AI DISCLAIMER\n\nFORMATTED: {VALID_RESPONSE}"
    assert result["response_guardrails"] == "passed"


@pytest.mark.asyncio
async def test_graph_no_action_synthesizes_no_answer_deterministically() -> None:
    """A NoAction routing ends the loop without a submit and synthesizes the legacy no-answer payload."""
    handler = FakeGenAIHandler([categorization("Sonstiges")])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    model = ScriptedChatModel(messages=iter([AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")])]))
    guardrails = FakeGuardrails(input_results=[True])
    judge = FakeJudge([])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]), guardrails, judge, kb_calls, format_calls
    )
    context = make_context()

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context
    )

    stored = context.submitted_answer
    assert isinstance(stored, NoAnswerPossible)
    assert "'No Action' is configured as NoAction" in stored.reasoning
    assert "'Sonstiges'" in stored.reasoning
    assert judge.calls == []
    assert format_calls == []
    assert guardrails.response_calls == []
    assert model.calls == [1]
    assert context.agent_turns == 1
    assert result["judge_outcome"].startswith("resolved NoAction action")
    assert result["formatted_answer"] == "skipped: payload is NoAnswerPossible, not an AnswerCandidate"
    assert result["response_guardrails"] == "skipped: payload is NoAnswerPossible, not an AnswerCandidate"


@pytest.mark.asyncio
async def test_graph_static_answer_resolves_configured_text() -> None:
    """A StaticAnswer routing resolves the configured static text without model involvement."""
    handler = FakeGenAIHandler([categorization("Ausweis")])
    resolver = FakeResolver(action_name="Static Reply")
    route_tool = build_route_tool(
        genai_handler=handler,
        assembler=FakeAssembler(),
        action_resolver=resolver,
        categories=CATEGORIES,
        actions_by_name=STATIC_ACTIONS_BY_NAME,
        no_category=NO_CATEGORY,
        no_action=NO_ACTION,
        max_categorize_attempts=3,
    )
    model = ScriptedChatModel(messages=iter([AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")])]))
    guardrails = FakeGuardrails(input_results=[True])
    judge = FakeJudge([])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]), guardrails, judge, kb_calls, format_calls
    )
    context = make_context()

    await graph.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context)

    stored = context.submitted_answer
    assert isinstance(stored, StaticAnswer)
    assert stored.response == "STATIC ANSWER TEXT"
    assert judge.calls == []
    assert format_calls == []
    assert guardrails.response_calls == []


@pytest.mark.asyncio
async def test_graph_submitted_no_answer_skips_judge_and_format() -> None:
    """A submitted no-answer payload passes through without judging, formatting, or response guardrails."""
    handler = FakeGenAIHandler([categorization("Ausweis")])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    reasoning = "y" * 150
    model = ScriptedChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")]),
                AIMessage(content="", tool_calls=[tool_call("submit_no_answer", "c2", reasoning=reasoning)]),
            ]
        )
    )
    guardrails = FakeGuardrails(input_results=[True])
    judge = FakeJudge([])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]), guardrails, judge, kb_calls, format_calls
    )
    context = make_context()

    await graph.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context)

    stored = context.submitted_answer
    assert isinstance(stored, NoAnswerPossible)
    assert stored.reasoning == reasoning
    assert judge.calls == []
    assert format_calls == []
    assert guardrails.response_calls == []


@pytest.mark.asyncio
async def test_graph_judge_failure_repairs_with_full_history() -> None:
    """A failed judgment routes a repair message back into the loop while keeping the full history."""
    first_response = "v1" * 100
    second_response = "v2" * 100
    handler = FakeGenAIHandler([categorization("Ausweis")])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    model = ScriptedChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")]),
                AIMessage(content="", tool_calls=[submit_answer_call("c2", first_response)]),
                AIMessage(content="", tool_calls=[submit_answer_call("c3", second_response)]),
            ]
        )
    )
    guardrails = FakeGuardrails(input_results=[True], response_results=[True])
    judge = FakeJudge(
        [
            JudgeResult(passed=False, reasoning="wrong tone", repair_instructions="Be polite."),
            JudgeResult(passed=True, reasoning="good"),
        ]
    )
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]),
        guardrails,
        judge,
        kb_calls,
        format_calls,
        max_repairs=2,
    )
    context = make_context()

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context
    )

    assert len(judge.calls) == 2
    assert judge.calls[0] == (USER_TEXT, first_response)
    stored = context.submitted_answer
    assert isinstance(stored, AnswerCandidate)
    assert stored.response == f"FORMATTED: {second_response}"
    assert stored.auto_publish is True
    assert result["repairs_used"] == 1
    assert result["judge_outcome"] == "judgment passed"
    repair_messages = [
        message
        for message in result["messages"]
        if isinstance(message, HumanMessage) and "Please improve the answer." in str(message.content)
    ]
    assert len(repair_messages) == 1
    assert "wrong tone" in repair_messages[0].content
    assert "Be polite." in repair_messages[0].content
    assert first_response in repair_messages[0].content
    assert context.agent_turns == 3
    assert model.calls == [1, 2, 3]
    assert len(format_calls) == 1


@pytest.mark.asyncio
async def test_graph_judge_exhaustion_disables_auto_publish() -> None:
    """Exhausting the repairs disables auto-publish while the answer is still formatted and checked."""
    first_response = "v1" * 100
    second_response = "v2" * 100
    handler = FakeGenAIHandler([categorization("Ausweis")])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    model = ScriptedChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")]),
                AIMessage(content="", tool_calls=[submit_answer_call("c2", first_response)]),
                AIMessage(content="", tool_calls=[submit_answer_call("c3", second_response)]),
            ]
        )
    )
    guardrails = FakeGuardrails(input_results=[True], response_results=[True])
    judge = FakeJudge(
        [
            JudgeResult(passed=False, reasoning="still wrong", repair_instructions="Try again."),
            JudgeResult(passed=False, reasoning="still wrong"),
        ]
    )
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]),
        guardrails,
        judge,
        kb_calls,
        format_calls,
        max_repairs=1,
    )
    context = make_context()

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context
    )

    stored = context.submitted_answer
    assert isinstance(stored, AnswerCandidate)
    assert stored.response == f"FORMATTED: {second_response}"
    assert stored.auto_publish is False
    assert len(judge.calls) == 2
    assert len(format_calls) == 1
    assert len(guardrails.response_calls) == 1
    assert result["judge_outcome"] == "judgment failed; 1 repairs exhausted; auto-publish disabled"


@pytest.mark.asyncio
async def test_graph_blocked_response_raises_guardrail_blocked_error() -> None:
    """A blocked generated response raises the guardrail blocked error out of the graph."""
    handler = FakeGenAIHandler([categorization("Ausweis")])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    model = ScriptedChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")]),
                AIMessage(content="", tool_calls=[submit_answer_call("c2", VALID_RESPONSE)]),
            ]
        )
    )
    guardrails = FakeGuardrails(input_results=[True], response_results=[False])
    judge = FakeJudge([JudgeResult(passed=True, reasoning="good")])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]), guardrails, judge, kb_calls, format_calls
    )
    context = make_context()

    with pytest.raises(GuardrailBlockedError):
        await graph.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context)


@pytest.mark.asyncio
async def test_graph_blocked_input_raises_guardrail_blocked_error_before_the_loop() -> None:
    """A blocked input raises the guardrail blocked error before the loop and the seed run."""
    handler = FakeGenAIHandler([])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    model = ScriptedChatModel(messages=iter([]))
    guardrails = FakeGuardrails(input_results=[False])
    judge = FakeJudge([])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]), guardrails, judge, kb_calls, format_calls
    )
    context = make_context()

    with pytest.raises(GuardrailBlockedError):
        await graph.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context)

    assert model.calls == []
    assert kb_calls == []
    assert guardrails.input_calls == [USER_TEXT]


@pytest.mark.asyncio
async def test_graph_guardrail_evaluation_failure_is_retryable() -> None:
    """A failing guardrail evaluation raises a retryable triage error."""
    handler = FakeGenAIHandler([])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    model = ScriptedChatModel(messages=iter([]))
    guardrails = FakeGuardrails(input_results=[GuardrailEvaluationError("guardrails down")])
    judge = FakeJudge([])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]), guardrails, judge, kb_calls, format_calls
    )
    context = make_context()

    with pytest.raises(TriageError) as excinfo:
        await graph.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context)

    assert excinfo.value.retryable is True


@pytest.mark.asyncio
async def test_graph_turn_budget_exhaustion_maps_to_no_answer() -> None:
    """Exhausting the turn budget ends the loop and maps the unsubmitted run to NoAnswerPossible."""
    handler = FakeGenAIHandler([categorization("Ausweis"), categorization("Ausweis")])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    model = ScriptedChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")]),
                AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c2")]),
            ]
        )
    )
    guardrails = FakeGuardrails(input_results=[True])
    judge = FakeJudge([])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()], max_turns=2),
        guardrails,
        judge,
        kb_calls,
        format_calls,
        max_turns=2,
    )
    context = make_context()

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context
    )

    stored = context.submitted_answer
    assert isinstance(stored, NoAnswerPossible)
    assert "turn budget" in stored.reasoning
    assert "without submitting" not in stored.reasoning
    assert model.calls == [1, 2]
    assert context.agent_turns == 2
    assert judge.calls == []
    assert format_calls == []
    assert result["judge_outcome"].startswith("no submission; No answer was generated because the agent turn budget")


@pytest.mark.asyncio
async def test_graph_missing_submission_gets_distinct_reasoning() -> None:
    """A run the model ended without a submit call is distinguished from turn-budget exhaustion."""
    handler = FakeGenAIHandler([categorization("Ausweis")])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    model = ScriptedChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")]),
                AIMessage(content="I could not complete the request."),
            ]
        )
    )
    guardrails = FakeGuardrails(input_results=[True])
    judge = FakeJudge([])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]), guardrails, judge, kb_calls, format_calls
    )
    context = make_context()

    await graph.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context)

    stored = context.submitted_answer
    assert isinstance(stored, NoAnswerPossible)
    assert "without submitting" in stored.reasoning
    assert "exhausted" not in stored.reasoning
    assert model.calls == [1, 2]
    assert context.agent_turns == 2
    assert judge.calls == []
    assert format_calls == []


@pytest.mark.asyncio
async def test_graph_missing_routing_on_first_turn_returns_no_answer() -> None:
    """A first model turn without tools uses the missing-routing no-answer fallback."""
    model = ScriptedChatModel(messages=iter([AIMessage(content="I cannot route this request.")]))
    guardrails = FakeGuardrails(input_results=[True])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(build_loop(model, build_submit_tools()), guardrails, FakeJudge([]), kb_calls, format_calls)
    context = make_context()

    await graph.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context)

    assert isinstance(context.submitted_answer, NoAnswerPossible)
    assert "without resolving a category and action" in context.submitted_answer.reasoning
    assert len(context.submitted_answer.reasoning) >= 100
    assert model.calls == [1]


@pytest.mark.asyncio
async def test_graph_triage_mode_hides_retrieval_and_answer_tools() -> None:
    """The triage graph seeds the KB, routes with route_request only, and finishes via submit_triage."""
    handler = FakeGenAIHandler([categorization("Ausweis")])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    model = ToolRecordingModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")]),
                AIMessage(content="", tool_calls=[tool_call("submit_triage", "c2", note="ok")]),
            ]
        )
    )
    guardrails = FakeGuardrails(input_results=[True])
    kb_calls: list[int] = []
    graph = build_triage_graph(
        loop=build_loop(model, [route_tool, submit_triage], include_knowledgebase=False),
        guardrail_service=guardrails,
    )
    context = make_context()

    await graph.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context)

    assert context.submitted_triage is True
    assert context.submitted_triage_note == "ok"
    assert context.category is not None and context.category.name == "Ausweis"
    assert kb_calls == []
    assert "route_request" in model.bound_tools
    assert "submit_triage" in model.bound_tools
    assert "search_knowledgebase" not in model.bound_tools
    assert "submit_answer" not in model.bound_tools
    assert "submit_no_answer" not in model.bound_tools
    assert model.calls == [1, 2]


@pytest.mark.asyncio
async def test_graph_category_wrong_error_propagates_through_the_graph() -> None:
    """An exhausted categorize budget propagates the category-wrong error out of the graph."""
    handler = FakeGenAIHandler([categorization("Unbekannt")])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver(), max_attempts=1)
    model = ScriptedChatModel(messages=iter([AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")])]))
    guardrails = FakeGuardrails(input_results=[True])
    judge = FakeJudge([])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]), guardrails, judge, kb_calls, format_calls
    )
    context = make_context()

    with pytest.raises(TriageCategoryWrongError) as excinfo:
        await graph.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context)

    assert excinfo.value.confidence == 0.9


@pytest.mark.asyncio
async def test_graph_empty_message_skips_categorization() -> None:
    """An empty prepared message falls back to no-category without any categorize call."""
    handler = FakeGenAIHandler([])
    route_tool = build_route_tool_with_fakes(handler, FakeResolver())
    model = ScriptedChatModel(messages=iter([AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")])]))
    guardrails = FakeGuardrails(input_results=[True])
    judge = FakeJudge([])
    kb_calls: list[int] = []
    format_calls: list[AnswerCandidate] = []
    graph = build_graph(
        build_loop(model, [route_tool, *build_submit_tools()]), guardrails, judge, kb_calls, format_calls
    )
    context = make_context(user_text="   ")

    await graph.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, config=GRAPH_CONFIG, context=context)

    assert handler.calls == []
    assert context.category == NO_CATEGORY
    assert context.action == NO_ACTION
    stored = context.submitted_answer
    assert isinstance(stored, NoAnswerPossible)
    assert "configured as NoAction" in stored.reasoning
    assert guardrails.input_calls == ["   "]
