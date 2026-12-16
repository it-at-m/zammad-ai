"""Tests for the agentic loop route_request tool."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from pydantic import Field

import app.agent.routing as routing_module
from app.agent.context import AgentContext
from app.agent.middleware import build_loop_exit_middleware, build_submit_gate_middleware
from app.agent.prompts import RoutingPrompts
from app.agent.routing import (
    ROUTE_TOOL_NAME,
    ROUTING_SKIPPED_AFTER_SUBMIT,
    RuleActionResolver,
    build_route_tool,
)
from app.agent.tools import build_submit_tools
from app.errors import GenAITimeoutError, TriageCategoryWrongError, TriageError
from app.models.answer import AnswerCandidate
from app.models.triage import CategorizationResult, DaysSinceRequestResponse, ProcessingIdResponse
from app.settings.triage import Action, ActionRule, ActionTypes, Category, Condition

VALID_RESPONSE = "x" * 200
VALID_SUBJECT = "x" * 50
USER_TEXT = "Mein Ausweis ist abgelaufen."
SESSION_ID = "session-1"

NO_CATEGORY = Category(name="Sonstiges")
NO_ACTION = Action(name="No Action", description="d", type=ActionTypes.NoAction)
ACTIONS_BY_NAME: dict[str, Action] = {
    "AI Answer": Action(name="AI Answer", description="d", type=ActionTypes.AIAnswer),
    "No Action": NO_ACTION,
}
CATEGORIES: list[Category] = [Category(name="Ausweis"), NO_CATEGORY]


class FakeAssembler:
    """Fake prompt assembler returning a fixed composed payload."""

    def __init__(self, system_prompt: str = "system", langfuse_prompt: Any = None) -> None:
        """Initialize the payload values and the call counter."""
        self.assemble_calls = 0
        self.system_prompt = system_prompt
        self.langfuse_prompt = langfuse_prompt

    def assemble(self) -> RoutingPrompts:
        """Return the fixed composed prompt payload and count the call."""
        self.assemble_calls += 1
        return RoutingPrompts(
            system_prompt=self.system_prompt,
            role_description="role",
            categories_prompt="categories",
            examples="examples",
            langfuse_prompt=self.langfuse_prompt,
        )


class FakeGenAIHandler:
    """Fake categorize sub-call scripting results and counting invocations."""

    def __init__(self, results: list[Any]) -> None:
        """Initialize the handler with the scripted results."""
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    async def categorize_ticket(
        self,
        *,
        message: str,
        role_description: str,
        categories: Any,
        categories_prompt: str,
        examples: str,
        session_id: str | None = None,
        system_prompt: str | None = None,
        langfuse_prompt: Any = None,
    ) -> Any:
        """Record the invocation and return the next scripted result or raise it."""
        self.calls.append(
            {
                "message": message,
                "role_description": role_description,
                "categories": categories,
                "categories_prompt": categories_prompt,
                "examples": examples,
                "session_id": session_id,
                "system_prompt": system_prompt,
                "langfuse_prompt": langfuse_prompt,
            }
        )
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class YieldingFakeGenAIHandler(FakeGenAIHandler):
    """Fake categorize sub-call that yields control to the event loop before each scripted result."""

    async def categorize_ticket(self, **kwargs: Any) -> Any:
        """Yield once, then delegate to the scripted parent."""
        await asyncio.sleep(0)
        return await super().categorize_ticket(**kwargs)


class FakeResolver:
    """Fake action-rule resolver recording calls and returning a fixed action name."""

    def __init__(self, action_name: str = "AI Answer") -> None:
        """Initialize the resolver with the scripted action name."""
        self.action_name = action_name
        self.calls: list[tuple[CategorizationResult, str, str | None]] = []

    async def resolve_action(
        self, categorization_result: CategorizationResult, message: str, session_id: str | None = None
    ) -> str:
        """Record the invocation and return the scripted action name."""
        self.calls.append((categorization_result, message, session_id))
        return self.action_name


def categorization(category_name: str | None, confidence: float = 0.9) -> CategorizationResult:
    """Build a categorization result for the given category name."""
    return CategorizationResult(
        category=Category(name=category_name) if category_name else None,
        reasoning="because",
        confidence=confidence,
    )


def make_context(**overrides: Any) -> AgentContext:
    """Build an AgentContext without validation for direct tool invocation."""
    values: dict[str, Any] = {
        "qdrant_kb_client": SimpleNamespace(),
        "dlf_client": None,
        "user_text": USER_TEXT,
        "session_id": SESSION_ID,
    }
    values.update(overrides)
    return AgentContext.model_construct(**values)


def make_runtime(context: AgentContext) -> Any:
    """Build a minimal tool runtime carrying the given context."""
    return SimpleNamespace(context=context)


def build_tool(
    handler: FakeGenAIHandler, resolver: FakeResolver, *, max_attempts: int = 3, assembler: FakeAssembler | None = None
) -> Any:
    """Build the route_request tool wired to the given fakes."""
    return build_route_tool(
        genai_handler=handler,
        assembler=assembler if assembler is not None else FakeAssembler(),
        action_resolver=resolver,
        categories=CATEGORIES,
        actions_by_name=ACTIONS_BY_NAME,
        no_category=NO_CATEGORY,
        no_action=NO_ACTION,
        max_categorize_attempts=max_attempts,
    )


@pytest.mark.asyncio
async def test_route_request_success_writes_context() -> None:
    """A valid categorization binds the configured category, resolves the action, and stores the outcome."""
    handler = FakeGenAIHandler([categorization("Ausweis")])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver)
    context = make_context()

    result = await route_tool.coroutine(runtime=make_runtime(context))

    assert context.category is not None and context.category.name == "Ausweis"
    assert context.action is ACTIONS_BY_NAME["AI Answer"]
    assert context.categorization is not None and context.categorization.confidence == 0.9
    assert context.categorize_attempts == 1
    assert len(handler.calls) == 1
    assert handler.calls[0]["message"] == USER_TEXT
    assert handler.calls[0]["session_id"] == SESSION_ID
    assert handler.calls[0]["role_description"] == "role"
    assert len(resolver.calls) == 1
    assert resolver.calls[0][1] == USER_TEXT
    assert resolver.calls[0][2] == SESSION_ID
    assert "Ausweis" in result


@pytest.mark.asyncio
async def test_route_request_retries_invalid_category_then_succeeds() -> None:
    """An invalid predicted category consumes one attempt and retries within the same tool call."""
    handler = FakeGenAIHandler([categorization("Unbekannt"), categorization("Ausweis", confidence=0.8)])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver)
    context = make_context()

    await route_tool.coroutine(runtime=make_runtime(context))

    assert len(handler.calls) == 2
    assert context.categorize_attempts == 2
    assert context.category is not None and context.category.name == "Ausweis"
    assert context.categorization is not None and context.categorization.confidence == 0.8
    assert len(resolver.calls) == 1


@pytest.mark.asyncio
async def test_route_request_raises_after_exhausted_attempts() -> None:
    """Exhausting the categorize budget raises the category-wrong error with the last confidence."""
    handler = FakeGenAIHandler([categorization("Unbekannt", 0.4), categorization("Unbekannt", 0.3)])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver, max_attempts=2)
    context = make_context()

    with pytest.raises(TriageCategoryWrongError) as excinfo:
        await route_tool.coroutine(runtime=make_runtime(context))

    assert excinfo.value.confidence == 0.3
    assert context.categorize_attempts == 2
    assert context.category is None
    assert context.action is None
    assert resolver.calls == []


@pytest.mark.asyncio
async def test_route_request_empty_message_falls_back_without_genai() -> None:
    """An empty prepared message resolves to no-category and no-action without any GenAI call."""
    handler = FakeGenAIHandler([])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver)
    context = make_context(user_text="   ")

    result = await route_tool.coroutine(runtime=make_runtime(context))

    assert handler.calls == []
    assert resolver.calls == []
    assert context.categorize_attempts == 0
    assert context.category == NO_CATEGORY
    assert context.action == NO_ACTION
    assert context.categorization is not None and context.categorization.confidence == 1.0
    assert "Sonstiges" in result


@pytest.mark.asyncio
async def test_route_request_genai_error_raises_retryable_triage_error() -> None:
    """A provider error during categorization raises a retryable triage error without consuming an attempt."""
    handler = FakeGenAIHandler([GenAITimeoutError("provider down")])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver)
    context = make_context()

    with pytest.raises(TriageError) as excinfo:
        await route_tool.coroutine(runtime=make_runtime(context))

    assert excinfo.value.retryable is True
    assert context.categorize_attempts == 0
    assert context.category is None


@pytest.mark.asyncio
async def test_route_request_no_category_skips_resolver() -> None:
    """A predicted no-category resolves to the no-action without consulting the action rules."""
    handler = FakeGenAIHandler([categorization("Sonstiges")])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver)
    context = make_context()

    await route_tool.coroutine(runtime=make_runtime(context))

    assert resolver.calls == []
    assert context.category == NO_CATEGORY
    assert context.action == NO_ACTION


@pytest.mark.asyncio
async def test_route_request_unknown_action_name_falls_back_to_no_action() -> None:
    """An unknown resolver action name falls back to the configured no-action."""
    handler = FakeGenAIHandler([categorization("Ausweis")])
    resolver = FakeResolver(action_name="Mystery Action")
    route_tool = build_tool(handler, resolver)
    context = make_context()

    await route_tool.coroutine(runtime=make_runtime(context))

    assert context.action == NO_ACTION


@pytest.mark.asyncio
async def test_route_request_accumulates_attempts_across_calls() -> None:
    """The categorize budget is shared across all route_request calls of a run."""
    handler = FakeGenAIHandler([categorization("Unbekannt"), categorization("Ausweis"), categorization("Ausweis")])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver)
    context = make_context()

    await route_tool.coroutine(runtime=make_runtime(context))
    await route_tool.coroutine(runtime=make_runtime(context))

    assert context.categorize_attempts == 3
    assert len(handler.calls) == 3


@pytest.mark.asyncio
async def test_route_request_budget_shared_across_calls() -> None:
    """A further route call raises the category-wrong error once the run's budget is spent."""
    handler = FakeGenAIHandler([categorization("Ausweis")])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver, max_attempts=1)
    context = make_context()

    await route_tool.coroutine(runtime=make_runtime(context))

    with pytest.raises(TriageCategoryWrongError) as excinfo:
        await route_tool.coroutine(runtime=make_runtime(context))

    assert excinfo.value.confidence == 0.9
    assert len(handler.calls) == 1


@pytest.mark.asyncio
async def test_route_request_categorize_uses_assembled_system_prompt() -> None:
    """The categorize sub-call receives the assembled system_prompt and langfuse_prompt."""
    langfuse_prompt = object()
    handler = FakeGenAIHandler([categorization("Ausweis")])
    resolver = FakeResolver()
    assembler = FakeAssembler(system_prompt="assembled routing policy", langfuse_prompt=langfuse_prompt)
    route_tool = build_tool(handler, resolver, assembler=assembler)
    context = make_context()

    await route_tool.coroutine(runtime=make_runtime(context))

    assert handler.calls[0]["system_prompt"] == "assembled routing policy"
    assert handler.calls[0]["langfuse_prompt"] is langfuse_prompt


@pytest.mark.asyncio
async def test_route_request_concurrent_calls_cannot_exceed_budget() -> None:
    """Concurrent route calls serialize so the categorize budget cannot be exceeded."""
    handler = YieldingFakeGenAIHandler([categorization("Ausweis"), categorization("Ausweis")])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver, max_attempts=1)
    context = make_context()

    outcomes = await asyncio.gather(
        route_tool.coroutine(runtime=make_runtime(context)),
        route_tool.coroutine(runtime=make_runtime(context)),
        return_exceptions=True,
    )

    succeeded = [outcome for outcome in outcomes if isinstance(outcome, str)]
    failed = [outcome for outcome in outcomes if isinstance(outcome, TriageCategoryWrongError)]
    assert len(succeeded) == 1
    assert len(failed) == 1
    assert failed[0].confidence == 0.9
    assert len(handler.calls) == 1
    assert context.categorize_attempts == 1


@pytest.mark.asyncio
async def test_route_request_skips_after_terminal_submission() -> None:
    """A route call after a terminal submission makes no GenAI call and leaves the stored routing unchanged."""
    handler = FakeGenAIHandler([categorization("Sonstiges")])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver)
    routed = categorization("Ausweis")
    context = make_context(
        category=CATEGORIES[0],
        action=ACTIONS_BY_NAME["AI Answer"],
        categorization=routed,
        submitted_triage=True,
    )

    result = await route_tool.coroutine(runtime=make_runtime(context))

    assert result == ROUTING_SKIPPED_AFTER_SUBMIT
    assert handler.calls == []
    assert resolver.calls == []
    assert context.category is CATEGORIES[0]
    assert context.action is ACTIONS_BY_NAME["AI Answer"]
    assert context.categorization is routed
    assert context.categorize_attempts == 0


@pytest.mark.asyncio
async def test_route_request_holds_submit_lock_while_routing() -> None:
    """Routing waits for the run's submit lock, the same lock the submit gate holds."""
    handler = FakeGenAIHandler([categorization("Ausweis")])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver)
    context = make_context()

    async with context._submit_lock:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(
                route_tool.coroutine(runtime=make_runtime(context)),
                timeout=0.05,
            )

    await route_tool.coroutine(runtime=make_runtime(context))

    assert len(handler.calls) == 1
    assert context.category is not None and context.category.name == "Ausweis"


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


def tool_call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    """Build a tool call dict for scripted AIMessages."""
    return {"name": name, "args": args, "id": call_id}


@pytest.mark.asyncio
async def test_loop_route_unlocks_submit_gate() -> None:
    """A scripted run: route_request resolves the routing and the submit gate lets the submit through."""
    handler = FakeGenAIHandler([categorization("Ausweis")])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver)
    script = [
        AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")]),
        AIMessage(
            content="",
            tool_calls=[tool_call("submit_answer", "c2", response=VALID_RESPONSE, documents=[], subject=VALID_SUBJECT)],
        ),
        AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c3")]),
    ]
    context = make_context()
    model = ScriptedChatModel(messages=iter(script))
    agent = create_agent(
        model=model,
        system_prompt="test loop",
        tools=[route_tool, *build_submit_tools()],
        context_schema=AgentContext,
        middleware=[build_submit_gate_middleware(), build_loop_exit_middleware()],
    )

    result = await agent.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, context=context)

    # The exit prevents the third model call after the submit.
    assert len(model.calls) == 2
    assert context.category is not None and context.category.name == "Ausweis"
    assert context.action is not None and context.action.type == ActionTypes.AIAnswer
    stored = context.submitted_answer
    assert isinstance(stored, AnswerCandidate)
    route_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.name == ROUTE_TOOL_NAME
    ]
    assert len(route_messages) == 1
    assert "Ausweis" in route_messages[0].content


@pytest.mark.asyncio
async def test_loop_concurrent_submit_and_route_keeps_routing_stable(monkeypatch: pytest.MonkeyPatch) -> None:
    """A submit accepted in the same batch as a re-route never sees the routing change afterwards.

    The re-route's categorize sub-call yields, so the concurrent submit can slip in while the
    route is mid-flight. The invariant holds for every interleaving: no routing outcome is
    stored after the terminal submission was accepted.
    """
    events: list[str] = []
    handler = YieldingFakeGenAIHandler([categorization("Ausweis"), categorization("Sonstiges")])
    resolver = FakeResolver()
    route_tool = build_tool(handler, resolver)

    original_store = routing_module._store_routing_result

    def spy_store(context: AgentContext, categorization: Any, category: Any, action: Any) -> str:
        events.append(f"route_store:{category.name}")
        return original_store(context, categorization, category, action)

    monkeypatch.setattr(routing_module, "_store_routing_result", spy_store)

    @tool(
        "submit_triage",
        description="Recording stand-in for submit_triage.",
        parse_docstring=False,
        response_format="content",
    )
    async def recording_submit_triage(runtime: ToolRuntime[AgentContext], note: str | None = None) -> str:
        """Store the terminal triage signal and record the moment it was accepted."""
        runtime.context.submitted_triage = True
        runtime.context.submitted_triage_note = note
        events.append("terminal_store")
        return "Triage submitted."

    script = [
        AIMessage(content="", tool_calls=[tool_call(ROUTE_TOOL_NAME, "c1")]),
        AIMessage(
            content="",
            tool_calls=[
                tool_call(ROUTE_TOOL_NAME, "c3"),
                tool_call("submit_triage", "c2"),
            ],
        ),
    ]
    context = make_context()
    model = ScriptedChatModel(messages=iter(script))
    agent = create_agent(
        model=model,
        system_prompt="test loop",
        tools=[route_tool, recording_submit_triage],
        context_schema=AgentContext,
        middleware=[build_submit_gate_middleware(), build_loop_exit_middleware()],
    )

    await agent.ainvoke({"messages": [HumanMessage(content="Bitte helfen")]}, context=context)

    # The exit prevents a third model call after the submit.
    assert len(model.calls) == 2
    assert context.submitted_triage is True
    # Invariant: the routing outcome was never stored after the terminal submission was accepted.
    terminal_index = events.index("terminal_store")
    route_store_indices = [index for index, event in enumerate(events) if event.startswith("route_store:")]
    assert route_store_indices, "The first route call must have stored its outcome."
    assert all(index < terminal_index for index in route_store_indices)
    # The final routing matches the last stored routing outcome.
    stored_categories = [event.split(":", 1)[1] for event in events if event.startswith("route_store:")]
    assert context.category is not None and context.category.name == stored_categories[-1]
    assert len(handler.calls) == len(stored_categories)


class FakeExtractionHandler:
    """Fake extraction sub-calls recording invocations with scripted responses."""

    def __init__(
        self,
        *,
        days_since_request: int | None = None,
        processing_id: str | None = None,
        error: Exception | None = None,
    ) -> None:
        """Initialize the fake with scripted extraction responses or a scripted failure."""
        self.days_since_request = days_since_request
        self.processing_id = processing_id
        self.error = error
        self.days_calls = 0
        self.processing_calls = 0

    async def extract_days_since_request(
        self, *, message: str, today: str, session_id: str | None = None
    ) -> DaysSinceRequestResponse:
        """Record the invocation and return the scripted response or raise."""
        del message, today, session_id
        self.days_calls += 1
        if self.error is not None:
            raise self.error
        return DaysSinceRequestResponse(days_since_request=self.days_since_request, reason="because")

    async def extract_processing_id(self, *, message: str, session_id: str | None = None) -> ProcessingIdResponse:
        """Record the invocation and return the scripted response or raise."""
        del message, session_id
        self.processing_calls += 1
        if self.error is not None:
            raise self.error
        return ProcessingIdResponse(processing_id=self.processing_id or "PID-1")


def make_resolver(handler: FakeExtractionHandler, rules: list[ActionRule]) -> RuleActionResolver:
    """Build the production rule resolver wired to the given fake handler."""
    return RuleActionResolver(
        handler=handler,
        action_rules=rules,
        no_category_name=NO_CATEGORY.name,
        no_action_name=NO_ACTION.name,
    )


@pytest.mark.asyncio
async def test_rule_action_resolver_returns_rule_action_without_extraction() -> None:
    """A matching rule without conditions resolves its action without extraction calls."""
    handler = FakeExtractionHandler()
    resolver = make_resolver(handler, [ActionRule(category_name="Ausweis", action_name="AI Answer")])

    action_name = await resolver.resolve_action(categorization("Ausweis"), USER_TEXT, SESSION_ID)

    assert action_name == "AI Answer"
    assert handler.days_calls == 0
    assert handler.processing_calls == 0


@pytest.mark.asyncio
async def test_rule_action_resolver_falls_back_for_missing_and_no_category() -> None:
    """A missing category and the no-category both resolve to the fallback action."""
    handler = FakeExtractionHandler()
    resolver = make_resolver(handler, [ActionRule(category_name="Ausweis", action_name="AI Answer")])

    assert await resolver.resolve_action(categorization(None), USER_TEXT, SESSION_ID) == NO_ACTION.name
    assert await resolver.resolve_action(categorization(NO_CATEGORY.name), USER_TEXT, SESSION_ID) == NO_ACTION.name
    assert handler.days_calls == 0
    assert handler.processing_calls == 0


@pytest.mark.asyncio
async def test_rule_action_resolver_evaluates_conditions_with_cached_extraction() -> None:
    """Ordered conditions are evaluated with the extraction result fetched at most once."""
    handler = FakeExtractionHandler(days_since_request=5)
    rules = [
        ActionRule(
            category_name="Ausweis",
            action_name="AI Answer",
            conditions=[
                Condition(priority=1, field="days_since_request", operator="greater", value=10, action_name="Escalate"),
                Condition(priority=2, field="days_since_request", operator="less", value=10, action_name="Remind"),
            ],
        )
    ]
    resolver = make_resolver(handler, rules)

    action_name = await resolver.resolve_action(categorization("Ausweis"), USER_TEXT, SESSION_ID)

    assert action_name == "Remind"
    assert handler.days_calls == 1


@pytest.mark.asyncio
async def test_rule_action_resolver_propagates_extraction_errors() -> None:
    """Extraction sub-call errors propagate unchanged; the route tool wraps them."""
    handler = FakeExtractionHandler(error=GenAITimeoutError("timeout"))
    rules = [
        ActionRule(
            category_name="Ausweis",
            action_name="AI Answer",
            conditions=[
                Condition(priority=1, field="days_since_request", operator="greater", value=3, action_name="Escalate")
            ],
        )
    ]
    resolver = make_resolver(handler, rules)

    with pytest.raises(GenAITimeoutError):
        await resolver.resolve_action(categorization("Ausweis"), USER_TEXT, SESSION_ID)
