"""Integration tests for the agent service facade."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from langchain.messages import AIMessage

import app.agent.service as service_module
from app.agent.service import BLOCKED_ANSWER_REASONING, AgentService
from app.answer.knowledgebase import QdrantKBClient
from app.errors import ActionExecutionError, GuardrailBlockedError
from app.models.answer import AnswerCandidate, NoAnswerPossible
from app.models.zammad import ZammadArticle, ZammadTicket
from app.settings import ZammadAISettings
from app.settings.triage import Action, ActionRule, ActionTypes, Category, StringTriagePrompts, TriageSettings
from test.test_agent_graph import FakeGuardrails
from test.test_agent_route import ScriptedChatModel, categorization, tool_call

VALID_RESPONSE = "x" * 200
VALID_SUBJECT = "x" * 50
USER_TEXT = "Mein Ausweis ist abgelaufen."


class FakeServiceGenAIHandler:
    """Fake GenAI handler matching the facade construction signature with scripted results."""

    def __init__(self, results: list[Any]) -> None:
        """Initialize the fake with the scripted categorization results."""
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []
        self.tags: list[str] = []

    def __call__(self, **kwargs: Any) -> "FakeServiceGenAIHandler":
        """Record the construction kwargs (parity with the real handler interface)."""
        self.tags = kwargs.get("tags") or []
        return self

    async def categorize_ticket(self, **kwargs: Any) -> Any:
        """Record the invocation and return the next scripted categorization."""
        self.calls.append(kwargs)
        return self.results.pop(0)

    async def extract_days_since_request(self, *, message: str, today: str, session_id: str | None = None) -> Any:
        """Extraction is not exercised by the facade tests; fail loudly if called."""
        raise AssertionError("extract_days_since_request must not be called without configured conditions")

    async def extract_processing_id(self, *, message: str, session_id: str | None = None) -> Any:
        """Extraction is not exercised by the facade tests; fail loudly if called."""
        raise AssertionError("extract_processing_id must not be called without configured conditions")


class FakeQdrantKBClient(QdrantKBClient):
    """Qdrant client stand-in that satisfies the context validation without connecting."""

    def __init__(self, **kwargs: Any) -> None:
        """Skip the real connection setup; the KB builder is stubbed in these tests."""
        del kwargs


async def _fake_kb_context(runtime: Any, query_model: Any, messages: Any) -> str:
    """Stub KB context builder standing in for `build_kb_context`."""
    del runtime, query_model, messages
    return "KB context"


def make_service(
    monkeypatch: pytest.MonkeyPatch,
    settings: ZammadAISettings,
    script: list[AIMessage],
    categorizations: list[Any],
) -> tuple[AgentService, ScriptedChatModel, FakeServiceGenAIHandler, FakeGuardrails]:
    """Build an AgentService wired to scripted fakes for model, GenAI handler, and KB builder."""
    handler = FakeServiceGenAIHandler(categorizations)
    model = ScriptedChatModel(messages=iter(script))
    monkeypatch.setattr(service_module, "GenAIHandler", lambda **kwargs: handler)
    monkeypatch.setattr(service_module, "get_chat_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(service_module, "build_kb_context", _fake_kb_context)
    monkeypatch.setattr(service_module, "QdrantKBClient", FakeQdrantKBClient)

    format_calls: list[Any] = []

    async def _fake_format(
        model: Any,
        candidate: Any,
        langfuse_client: Any,
        prompt: str,
        langfuse_prompt: Any,
        *,
        session_id: str | None = None,
        tags: list[str] | None = None,
    ) -> Any:
        """Format chain stand-in returning the candidate unchanged."""
        del model, langfuse_client, prompt, langfuse_prompt, session_id, tags
        format_calls.append(candidate)
        return candidate

    monkeypatch.setattr(service_module, "format_answer", _fake_format)
    guardrails = FakeGuardrails(input_results=[True], response_results=[True])
    service = AgentService(
        settings=settings,
        guardrail_service=guardrails,  # ty: ignore[invalid-argument-type]
        preparser_service=SimpleNamespace(preparse=lambda text: text),  # ty: ignore[invalid-argument-type]
        zammad_client=SimpleNamespace(),  # ty: ignore[invalid-argument-type]
    )
    setattr(service, "_test_format_calls", format_calls)
    return service, model, handler, guardrails


def ai_answer_settings(settings_factory: Callable[..., ZammadAISettings]) -> ZammadAISettings:
    """Build settings with an AIAnswer action and a rule routing the Ausweis category to it."""
    triage = TriageSettings(
        categories=[Category(name="Unknown"), Category(name="Ausweis")],
        no_category_name="Unknown",
        actions=[
            Action(name="No Action", description="No action", type=ActionTypes.NoAction),
            Action(name="AI Answer", description="AI answer", type=ActionTypes.AIAnswer),
        ],
        no_action_name="No Action",
        action_rules=[ActionRule(category_name="Ausweis", action_name="AI Answer")],
        prompts=StringTriagePrompts(),
    )
    return settings_factory(triage=triage)


@pytest.mark.asyncio
async def test_run_triage_returns_routing_outcome(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """The triage graph routes the message and the facade maps the context to a TriageResult."""
    script = [AIMessage(content="", tool_calls=[tool_call("route_request", "c1")])]
    service, model, handler, _ = make_service(monkeypatch, settings_factory(), script, [categorization("General")])

    result = await service.run_triage(USER_TEXT, "session-1")

    assert result.category is not None and result.category.name == "General"
    assert result.action is not None and result.action.name == "No Action"
    assert result.reasoning == "because"
    assert result.confidence == 0.9
    assert result.user_text == USER_TEXT
    assert result.session_id == "session-1"
    assert len(model.calls) == 1
    assert len(handler.calls) == 1


@pytest.mark.asyncio
async def test_run_triage_empty_message_short_circuits(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """An empty message resolves the fallback result without any model involvement."""
    service, model, handler, guardrails = make_service(monkeypatch, settings_factory(), [], [])

    result = await service.run_triage("   ")

    assert result.category is not None and result.category.name == "Unknown"
    assert result.action is not None and result.action.name == "No Action"
    assert result.reasoning == "Empty message cannot be categorized"
    assert result.confidence == 1.0
    assert model.calls == []
    assert handler.calls == []
    assert guardrails.input_calls == []


@pytest.mark.asyncio
async def test_run_ticket_full_pipeline(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """The ticket graph routes, submits, and the facade returns triage and answer payloads."""
    script = [
        AIMessage(content="", tool_calls=[tool_call("route_request", "c1")]),
        AIMessage(
            content="",
            tool_calls=[tool_call("submit_answer", "c2", response=VALID_RESPONSE, documents=[], subject=VALID_SUBJECT)],
        ),
    ]
    service, model, handler, guardrails = make_service(
        monkeypatch, ai_answer_settings(settings_factory), script, [categorization("Ausweis")]
    )
    ticket = ZammadTicket(id=42, articles=[ZammadArticle(id=1, ticket_id=42, text=USER_TEXT)])

    result = await service.run_ticket(ticket, session_id="session-1")

    assert result.triage.category is not None and result.triage.category.name == "Ausweis"
    assert result.triage.action is not None and result.triage.action.name == "AI Answer"
    # Legacy verbatim: document parsing off appends the attachment count notice.
    assert result.triage.user_text == USER_TEXT + "\n\n0 attachments were included."
    answer = result.answer.response
    assert isinstance(answer, AnswerCandidate)
    assert answer.response == VALID_RESPONSE
    assert answer.subject == VALID_SUBJECT
    assert result.answer.trace_id is None
    assert len(model.calls) == 2
    assert len(handler.calls) == 1
    assert len(getattr(service, "_test_format_calls")) == 1
    # The entry guardrails saw the prepared ticket message (including the legacy attachment notice).
    assert guardrails.input_calls == [USER_TEXT + "\n\n0 attachments were included."]


@pytest.mark.asyncio
async def test_run_ticket_without_articles_returns_fallback(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """A ticket without articles short-circuits to the legacy fallback without model involvement."""
    service, model, handler, guardrails = make_service(monkeypatch, settings_factory(), [], [])

    result = await service.run_ticket(ZammadTicket(id=42, articles=[]))

    assert result.triage.reasoning == "No articles found"
    assert result.triage.category is not None and result.triage.category.name == "Unknown"
    assert result.triage.action is not None and result.triage.action.name == "No Action"
    answer = result.answer.response
    assert isinstance(answer, NoAnswerPossible)
    assert "NoAction" in answer.reasoning
    assert model.calls == []
    assert handler.calls == []
    assert guardrails.input_calls == []


@pytest.mark.asyncio
async def test_run_ticket_text_full_pipeline(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """The text entry runs the same graph as run_ticket without the attachment notice."""
    script = [
        AIMessage(content="", tool_calls=[tool_call("route_request", "c1")]),
        AIMessage(
            content="",
            tool_calls=[tool_call("submit_answer", "c2", response=VALID_RESPONSE, documents=[], subject=VALID_SUBJECT)],
        ),
    ]
    service, model, handler, guardrails = make_service(
        monkeypatch, ai_answer_settings(settings_factory), script, [categorization("Ausweis")]
    )

    result = await service.run_ticket_text(USER_TEXT, "session-1")

    assert result.triage.category is not None and result.triage.category.name == "Ausweis"
    assert result.triage.action is not None and result.triage.action.name == "AI Answer"
    # No Zammad ticket means no attachment handling, so the text stays unchanged.
    assert result.triage.user_text == USER_TEXT
    answer = result.answer.response
    assert isinstance(answer, AnswerCandidate)
    assert answer.response == VALID_RESPONSE
    assert answer.subject == VALID_SUBJECT
    assert result.answer.trace_id is None
    assert result.triage.session_id == "session-1"
    assert len(model.calls) == 2
    assert len(handler.calls) == 1
    assert guardrails.input_calls == [USER_TEXT]


@pytest.mark.asyncio
async def test_run_ticket_text_empty_message_short_circuits(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """An empty message resolves the fallback pipeline result without model involvement."""
    service, model, handler, guardrails = make_service(monkeypatch, settings_factory(), [], [])

    result = await service.run_ticket_text("   ")

    assert result.triage.reasoning == "Empty message cannot be categorized"
    assert result.triage.category is not None and result.triage.category.name == "Unknown"
    assert result.triage.action is not None and result.triage.action.name == "No Action"
    answer = result.answer.response
    assert isinstance(answer, NoAnswerPossible)
    assert "NoAction" in answer.reasoning
    assert model.calls == []
    assert handler.calls == []
    assert guardrails.input_calls == []


@pytest.mark.asyncio
async def test_run_answer_no_action_is_deterministic(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """A pre-seeded NoAction action finishes without a single model call."""
    service, model, handler, _ = make_service(monkeypatch, ai_answer_settings(settings_factory), [], [])

    result = await service.run_answer("Ausweis", "No Action", USER_TEXT, "session-1", 42)

    answer = result.response
    assert isinstance(answer, NoAnswerPossible)
    assert "NoAction" in answer.reasoning
    assert "Ausweis" in answer.reasoning
    assert model.calls == []
    assert handler.calls == []


@pytest.mark.asyncio
async def test_run_answer_unknown_action_raises(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """An unknown action name fails fast with the legacy action resolution error."""
    service, model, handler, _ = make_service(monkeypatch, ai_answer_settings(settings_factory), [], [])

    with pytest.raises(ActionExecutionError, match="No action found with name: Nonsense"):
        await service.run_answer("Ausweis", "Nonsense", USER_TEXT)

    assert model.calls == []
    assert handler.calls == []


@pytest.mark.asyncio
async def test_run_answer_generates_session_id(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """A missing session id is generated before the run starts."""
    service, model, handler, _ = make_service(
        monkeypatch,
        ai_answer_settings(settings_factory),
        [AIMessage(content="", tool_calls=[tool_call("submit_answer", "c1", response=VALID_RESPONSE, documents=[])])],
        [],
    )

    result = await service.run_answer("Ausweis", "AI Answer", USER_TEXT)

    assert result.response is not None
    # The context carried a generated session id, so the submit gate accepted the answer.
    assert isinstance(result.response, AnswerCandidate)
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_run_ticket_input_block_returns_fallback(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """A blocked input resolves the legacy no-category fallback without raising."""
    service, model, handler, guardrails = make_service(
        monkeypatch,
        ai_answer_settings(settings_factory),
        [],
        [],
    )
    guardrails.input_results = [False]
    ticket = ZammadTicket(id=42, articles=[ZammadArticle(id=1, ticket_id=42, text=USER_TEXT)])

    result = await service.run_ticket(ticket, session_id="session-1")

    assert result.triage.category is not None and result.triage.category.name == "Unknown"
    assert result.triage.action is not None and result.triage.action.name == "No Action"
    assert result.triage.reasoning == "Guardrails blocked the input, so no categorization was performed."
    assert result.triage.confidence == 1.0
    answer = result.answer.response
    assert isinstance(answer, NoAnswerPossible)
    assert answer.reasoning == BLOCKED_ANSWER_REASONING
    assert model.calls == []
    assert handler.calls == []


@pytest.mark.asyncio
async def test_run_ticket_response_block_keeps_triage(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """A blocked generated response keeps the routed triage and returns the no-answer payload."""
    script = [
        AIMessage(content="", tool_calls=[tool_call("route_request", "c1")]),
        AIMessage(
            content="",
            tool_calls=[tool_call("submit_answer", "c2", response=VALID_RESPONSE, documents=[], subject=VALID_SUBJECT)],
        ),
    ]
    service, model, handler, guardrails = make_service(
        monkeypatch,
        ai_answer_settings(settings_factory),
        script,
        [categorization("Ausweis")],
    )
    guardrails.response_results = [False]
    ticket = ZammadTicket(id=42, articles=[ZammadArticle(id=1, ticket_id=42, text=USER_TEXT)])

    result = await service.run_ticket(ticket, session_id="session-1")

    assert result.triage.category is not None and result.triage.category.name == "Ausweis"
    assert result.triage.action is not None and result.triage.action.name == "AI Answer"
    answer = result.answer.response
    assert isinstance(answer, NoAnswerPossible)
    assert answer.reasoning == BLOCKED_ANSWER_REASONING
    assert len(model.calls) == 2
    assert len(handler.calls) == 1


@pytest.mark.asyncio
async def test_run_triage_input_block_returns_fallback(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """A blocked input in triage mode resolves the legacy no-category fallback."""
    service, model, handler, guardrails = make_service(monkeypatch, settings_factory(), [], [])
    guardrails.input_results = [False]

    result = await service.run_triage(USER_TEXT, "session-1")

    assert result.category is not None and result.category.name == "Unknown"
    assert result.action is not None and result.action.name == "No Action"
    assert result.reasoning == "Guardrails blocked the input, so no categorization was performed."
    assert result.confidence == 1.0
    assert result.user_text == USER_TEXT
    assert result.session_id == "session-1"
    assert model.calls == []
    assert handler.calls == []


@pytest.mark.asyncio
async def test_run_answer_block_still_raises(monkeypatch: pytest.MonkeyPatch, settings_factory) -> None:
    """A blocked input in answer mode propagates so the API maps it to an HTTP error."""
    service, model, handler, guardrails = make_service(monkeypatch, ai_answer_settings(settings_factory), [], [])
    guardrails.input_results = [False]

    with pytest.raises(GuardrailBlockedError):
        await service.run_answer("Ausweis", "AI Answer", USER_TEXT)

    assert model.calls == []
    assert handler.calls == []
