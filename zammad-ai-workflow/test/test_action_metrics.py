"""Tests for Kafka business metrics emitted by the action service."""

from collections.abc import Callable
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.action.service import ActionService
from app.errors import TicketAlreadyProcessedError
from app.metrics import KAFKA_TICKET_OUTCOMES_TOTAL
from app.models.answer import AnswerCandidate, AnswerResult, NoAnswerPossible, StaticAnswer
from app.models.triage import TriageResult
from app.models.zammad import ZammadArticle, ZammadTicket
from app.settings import ZammadAISettings
from app.settings.triage import Action, ActionTypes, Category


class _FakeObservation:
    trace_id = "fresh-trace-id"

    def __enter__(self) -> "_FakeObservation":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def update(self, **_kwargs: object) -> None:
        return None


class _FakeLangfuse:
    def __init__(self) -> None:
        self.last_session_id: str | None = None

    def update_current_trace(self, *, session_id: str) -> None:
        self.last_session_id = session_id

    def start_as_current_observation(self, **_kwargs: object) -> _FakeObservation:
        return _FakeObservation()


class _FakeLangfuseClient:
    def __init__(self, last_trace_id: str | None) -> None:
        self.langfuse = _FakeLangfuse()
        self.langfuse_handler = MagicMock(last_trace_id=last_trace_id)


def _get_outcome_counter_value(*, category: str, action_type: str, outcome: str) -> float:
    for metric in KAFKA_TICKET_OUTCOMES_TOTAL.collect():
        for sample in metric.samples:
            if sample.name != "zammad_ai_kafka_ticket_outcomes_total":
                continue
            if sample.labels == {"category": category, "action_type": action_type, "outcome": outcome}:
                return sample.value
    return 0.0


def _build_action_service(settings: ZammadAISettings) -> tuple[ActionService, AsyncMock, AsyncMock]:
    service = ActionService.__new__(ActionService)
    service.settings = settings
    service.langfuse_client = None
    service.guardrail_service = MagicMock()
    service.max_user_text_length = settings.max_user_text_length
    service.zammad_client = MagicMock()
    service.zammad_client.get_ticket = AsyncMock(
        return_value=ZammadTicket(
            id=1,
            articles=[ZammadArticle(id=1, ticket_id=1, text="Frage", internal=False)],
        )
    )
    post_answer_mock = AsyncMock()
    post_shared_draft_mock = AsyncMock()
    service.zammad_client.post_answer = post_answer_mock
    service.zammad_client.post_shared_draft = post_shared_draft_mock
    setattr(service, "_post_feedback_internal_note", AsyncMock())
    return service, post_answer_mock, post_shared_draft_mock


def _answer_result(
    response: AnswerCandidate | StaticAnswer | NoAnswerPossible,
    trace_id: str | None = None,
) -> AnswerResult:
    return AnswerResult(response=response, trace_id=trace_id)


@pytest.mark.asyncio
async def test_execute_action_counts_posted_answer_metric(settings_factory: Callable[..., ZammadAISettings]) -> None:
    """Posted answers should increment the Kafka answered counter."""
    baseline = _get_outcome_counter_value(category="General", action_type="static_answer", outcome="answer")
    settings = settings_factory()
    service, post_answer_mock, _ = _build_action_service(settings)
    triage = TriageResult(
        user_text="Frage",
        category=Category(name="General", auto_publish=True),
        action=Action(name="Static", description="Static", type=ActionTypes.StaticAnswer, answer="Antwort"),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(
        ticket_id=1, triage=triage, answer_result=_answer_result(StaticAnswer(response="Antwort"))
    )

    post_answer_mock.assert_awaited_once()
    feedback_note_mock = cast(AsyncMock, service._post_feedback_internal_note)
    feedback_note_mock.assert_not_awaited()
    assert _get_outcome_counter_value(category="General", action_type="static_answer", outcome="answer") == baseline + 1


@pytest.mark.asyncio
async def test_execute_action_counts_posted_shared_draft_metric(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Posted shared drafts should increment the Kafka answered counter."""
    baseline = _get_outcome_counter_value(category="General", action_type="ai_answer", outcome="shared_draft")
    settings = settings_factory()
    settings.frontend.feedback.post_internal_note = False
    service, _, post_shared_draft_mock = _build_action_service(settings)
    triage = TriageResult(
        user_text="Frage",
        session_id="categorization-session",
        category=Category(name="General", auto_publish=False),
        action=Action(name="AI", description="AI", type=ActionTypes.AIAnswer),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(
        ticket_id=1, triage=triage, answer_result=_answer_result(StaticAnswer(response="Entwurf"))
    )

    post_shared_draft_mock.assert_awaited_once()
    assert (
        _get_outcome_counter_value(category="General", action_type="ai_answer", outcome="shared_draft") == baseline + 1
    )


@pytest.mark.asyncio
async def test_execute_action_counts_no_answer_possible_as_manual_metric(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """No-answer outcomes should increment the Kafka manual counter."""
    baseline = _get_outcome_counter_value(category="General", action_type="ai_answer", outcome="manual")
    settings = settings_factory()
    service, post_answer_mock, post_shared_draft_mock = _build_action_service(settings)
    post_no_action_internal_note_mock = AsyncMock()
    setattr(service, "_post_no_action_internal_note", post_no_action_internal_note_mock)
    triage = TriageResult(
        user_text="Frage",
        category=Category(name="General", auto_publish=False),
        action=Action(name="AI", description="AI", type=ActionTypes.AIAnswer),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(
        ticket_id=1,
        triage=triage,
        answer_result=_answer_result(NoAnswerPossible(reasoning="Keine Antwort moeglich. " * 5)),
    )

    post_answer_mock.assert_not_awaited()
    post_shared_draft_mock.assert_not_awaited()
    post_no_action_internal_note_mock.assert_awaited_once()
    assert _get_outcome_counter_value(category="General", action_type="ai_answer", outcome="manual") == baseline + 1


@pytest.mark.asyncio
async def test_execute_action_skips_duplicate_check_when_disabled(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Duplicate detection disabled should avoid ticket re-fetches."""
    settings = settings_factory()
    settings.zammad.duplicate_detection_enabled = False
    service, _, _ = _build_action_service(settings)
    triage = TriageResult(
        user_text="Frage",
        category=Category(name="General", auto_publish=True),
        action=Action(name="Static", description="Static", type=ActionTypes.StaticAnswer, answer="Antwort"),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(
        ticket_id=1, triage=triage, answer_result=_answer_result(StaticAnswer(response="Antwort"))
    )

    cast(AsyncMock, service.zammad_client.get_ticket).assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_action_posts_feedback_note_for_standard_shared_draft(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Standard answers posted as shared drafts should receive a feedback note."""
    settings = settings_factory()
    settings.frontend.feedback.post_internal_note = True
    service, _, _ = _build_action_service(settings)
    feedback_note_mock = cast(AsyncMock, service._post_feedback_internal_note)
    service.langfuse_client = cast(Any, _FakeLangfuseClient(None))
    triage = TriageResult(
        user_text="Frage",
        category=Category(name="General", auto_publish=False),
        action=Action(name="Standard", description="Standard", type=ActionTypes.StaticAnswer, answer="Antwort"),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(
        ticket_id=1,
        triage=triage,
        answer_result=_answer_result(StaticAnswer(response="Standardantwort"), trace_id="fresh-trace-id"),
    )

    feedback_note_mock.assert_awaited_once_with(
        ticket_id=1,
        user_text="Frage",
        response=StaticAnswer(response="Standardantwort"),
        trace_id="fresh-trace-id",
        allow_in_ai_group=False,
        allow_no_answer_internal_note=False,
    )


@pytest.mark.asyncio
async def test_execute_action_posts_feedback_note_for_ai_shared_draft_with_captured_trace_id(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """AI shared drafts should forward the trace captured before posting the draft."""
    settings = settings_factory()
    settings.frontend.feedback.post_internal_note = True
    service, _, _ = _build_action_service(settings)
    feedback_note_mock = cast(AsyncMock, service._post_feedback_internal_note)
    service.langfuse_client = cast(Any, _FakeLangfuseClient("fresh-trace-id"))
    response = AnswerCandidate(
        subject="S" * 50,
        response="A" * 200,
        documents=[],
        auto_publish=False,
    )
    triage = TriageResult(
        user_text="Frage",
        category=Category(name="General", auto_publish=False),
        action=Action(name="AI", description="AI", type=ActionTypes.AIAnswer),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(
        ticket_id=1,
        triage=triage,
        answer_result=_answer_result(response, trace_id="fresh-trace-id"),
    )

    feedback_note_mock.assert_awaited_once_with(
        ticket_id=1,
        user_text="Frage",
        response=response,
        trace_id="fresh-trace-id",
        allow_in_ai_group=False,
        allow_no_answer_internal_note=False,
    )


@pytest.mark.asyncio
async def test_execute_action_posts_feedback_note_for_auto_published_answer(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Auto-published AI answers should still receive a feedback note when enabled."""
    settings = settings_factory()
    settings.frontend.feedback.post_internal_note = True
    service, post_answer_mock, _ = _build_action_service(settings)
    feedback_note_mock = cast(AsyncMock, service._post_feedback_internal_note)
    response = AnswerCandidate(
        subject="S" * 50,
        response="A" * 200,
        documents=[],
        auto_publish=True,
    )
    triage = TriageResult(
        user_text="Frage",
        category=Category(name="General", auto_publish=True),
        action=Action(name="AI", description="AI", type=ActionTypes.AIAnswer),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(
        ticket_id=1,
        triage=triage,
        answer_result=_answer_result(response, trace_id="fresh-trace-id"),
    )

    post_answer_mock.assert_awaited_once()
    assert cast(Any, post_answer_mock).await_args.kwargs["internal"] is False
    feedback_note_mock.assert_awaited_once_with(
        ticket_id=1,
        user_text="Frage",
        response=response,
        trace_id="fresh-trace-id",
        allow_in_ai_group=False,
        allow_no_answer_internal_note=False,
        allow_ai_public_note=True,
        published=True,
    )


@pytest.mark.asyncio
async def test_execute_action_posts_feedback_note_for_auto_published_static_answer_with_fresh_trace(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Auto-published static answers should create a fresh trace for the feedback note."""
    settings = settings_factory()
    settings.frontend.feedback.post_internal_note = True
    service, post_answer_mock, _ = _build_action_service(settings)
    feedback_note_mock = cast(AsyncMock, service._post_feedback_internal_note)
    service.langfuse_client = cast(Any, _FakeLangfuseClient("stale-trace-id"))
    response = StaticAnswer(response="Antwort")
    triage = TriageResult(
        user_text="Frage",
        session_id="categorization-session",
        category=Category(name="General", auto_publish=True),
        action=Action(name="Static", description="Static", type=ActionTypes.StaticAnswer, answer="Antwort"),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(ticket_id=1, triage=triage, answer_result=_answer_result(response))

    post_answer_mock.assert_awaited_once()
    feedback_note_mock.assert_awaited_once_with(
        ticket_id=1,
        user_text="Frage",
        response=response,
        trace_id="fresh-trace-id",
        allow_in_ai_group=False,
        allow_no_answer_internal_note=False,
        allow_ai_public_note=True,
        published=True,
    )
    assert service.langfuse_client.langfuse_handler.last_trace_id == "fresh-trace-id"


@pytest.mark.asyncio
async def test_execute_action_swallows_feedback_note_failure_for_published_answer(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """A failed feedback note must not fail the action after the answer was published."""
    settings = settings_factory()
    settings.frontend.feedback.post_internal_note = True
    service, post_answer_mock, _ = _build_action_service(settings)
    feedback_note_mock = cast(AsyncMock, service._post_feedback_internal_note)
    feedback_note_mock.side_effect = RuntimeError("note failed")
    response = AnswerCandidate(
        subject="S" * 50,
        response="A" * 200,
        documents=[],
        auto_publish=True,
    )
    triage = TriageResult(
        user_text="Frage",
        category=Category(name="General", auto_publish=True),
        action=Action(name="AI", description="AI", type=ActionTypes.AIAnswer),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(
        ticket_id=1,
        triage=triage,
        answer_result=_answer_result(response, trace_id="fresh-trace-id"),
    )

    post_answer_mock.assert_awaited_once()
    feedback_note_mock.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("last_trace_id", [None, "stale-trace-id"])
async def test_execute_action_posts_static_answer_feedback_note_with_fresh_trace(
    settings_factory: Callable[..., ZammadAISettings], last_trace_id: str | None
) -> None:
    """Static answers should create a fresh trace when posting feedback links."""
    settings = settings_factory()
    settings.frontend.feedback.post_internal_note = True
    settings.frontend.base_url = "https://example.com"
    service, post_answer_mock, _ = _build_action_service(settings)
    delattr(service, "_post_feedback_internal_note")
    service.langfuse_client = cast(Any, _FakeLangfuseClient(last_trace_id))

    response = StaticAnswer(response="Antwort")
    langfuse_client = service.langfuse_client
    assert langfuse_client.langfuse_handler.last_trace_id == last_trace_id
    trace_id = service._create_feedback_trace(
        user_text="Frage",
        response=response,
        session_id="categorization-session",
    )
    assert trace_id == "fresh-trace-id"
    await service._post_feedback_internal_note(
        ticket_id=1,
        user_text="Frage",
        response=response,
        trace_id=trace_id,
    )
    post_answer_mock.assert_awaited_once()
    assert "trace_id=fresh-trace-id" in cast(Any, post_answer_mock).await_args.kwargs["text"]


@pytest.mark.asyncio
async def test_post_feedback_internal_note_allows_ticket_already_in_ai_group(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Retry processing in the AI group should still allow posting the feedback note."""
    settings = settings_factory()
    settings.frontend.base_url = "https://example.com"
    settings.zammad.ai_ticket_group_id = 99
    settings.zammad.ai_ticket_group_name = "AI-Group"
    service, post_answer_mock, _ = _build_action_service(settings)
    delattr(service, "_post_feedback_internal_note")
    service.langfuse_client = cast(Any, _FakeLangfuseClient("fresh-trace-id"))
    service.zammad_client.get_ticket = AsyncMock(
        return_value=ZammadTicket(
            id=1,
            group_id=99,
            group_name="AI-Group",
            articles=[ZammadArticle(id=1, ticket_id=1, text="Frage", internal=False)],
        )
    )

    await service._post_feedback_internal_note(
        ticket_id=1,
        user_text="Frage",
        response=StaticAnswer(response="Antwort"),
        trace_id="fresh-trace-id",
        allow_in_ai_group=True,
    )

    post_answer_mock.assert_awaited_once()
    assert cast(Any, post_answer_mock).await_args.kwargs["internal"] is True


@pytest.mark.asyncio
async def test_execute_action_retry_skips_duplicate_no_answer_note_and_posts_feedback(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """A retry after a failed feedback note must not duplicate the no-answer note and must post the feedback note."""
    settings = settings_factory()
    settings.frontend.feedback.post_internal_note = True
    settings.frontend.base_url = "https://example.com"
    assert settings.triage is not None
    settings.triage.no_action_internal_note = "Kategorie: {category}; Aktion: {action}; Grund: {reason}"
    settings.zammad.ai_ticket_group_id = 99
    settings.zammad.ai_ticket_group_name = "AI-Group"
    service, post_answer_mock, _ = _build_action_service(settings)
    feedback_note_mock = cast(AsyncMock, service._post_feedback_internal_note)
    service.langfuse_client = cast(Any, _FakeLangfuseClient(None))
    service.zammad_client.get_ticket = AsyncMock(
        return_value=ZammadTicket(
            id=1,
            group_id=99,
            group_name="AI-Group",
            articles=[
                ZammadArticle(id=1, ticket_id=1, text="Frage", internal=False),
                ZammadArticle(
                    id=2,
                    ticket_id=1,
                    text="No answer possible. Explanation: insufficient data.",
                    internal=True,
                    subject="No answer generation possible",
                ),
            ],
        )
    )
    response = NoAnswerPossible(reasoning="Keine Antwort moeglich. " * 5)
    triage = TriageResult(
        user_text="Frage",
        category=Category(name="General", auto_publish=False),
        action=Action(name="AI", description="AI", type=ActionTypes.AIAnswer),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(
        ticket_id=1,
        triage=triage,
        answer_result=_answer_result(response),
        allow_in_ai_group=True,
        allow_no_answer_internal_note=True,
    )

    post_answer_mock.assert_not_awaited()
    feedback_note_mock.assert_awaited_once_with(
        ticket_id=1,
        user_text="Frage",
        response=response,
        trace_id="fresh-trace-id",
        allow_in_ai_group=True,
        allow_no_answer_internal_note=True,
    )


@pytest.mark.asyncio
async def test_execute_action_counts_manual_metric_for_no_action(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Kafka NoAction execution should increment the manual counter."""
    baseline = _get_outcome_counter_value(category="General", action_type="no_action", outcome="manual")
    settings = settings_factory()
    assert settings.triage is not None
    settings.triage.no_action_internal_note = None
    service, _, _ = _build_action_service(settings)
    triage = TriageResult(
        user_text="Frage",
        category=Category(name="General", auto_publish=False),
        action=Action(name="No Action", description="No Action", type=ActionTypes.NoAction),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(
        ticket_id=1,
        triage=triage,
        answer_result=_answer_result(
            NoAnswerPossible(
                reasoning="manual outcome generated by Kafka NoAction execution for a ticket that requires no automated response"
            )
        ),
    )

    assert _get_outcome_counter_value(category="General", action_type="no_action", outcome="manual") == baseline + 1


@pytest.mark.asyncio
async def test_execute_action_rechecks_ticket_before_posting_answer(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """A ticket that changes to already-processed state after generation must not be posted."""
    settings = settings_factory()
    settings.zammad.ai_ticket_group_id = 99
    settings.zammad.ai_ticket_group_name = "AI-Group"
    service, post_answer_mock, _ = _build_action_service(settings)
    initial_ticket = ZammadTicket(
        id=1,
        group_id=31,
        articles=[
            ZammadArticle(id=1, ticket_id=1, text="Inhalt des Anliegens", internal=False),
            ZammadArticle(id=2, ticket_id=1, text="Eingang Ihres Anliegens", internal=False),
            ZammadArticle(id=3, ticket_id=1, text="Dokumentation von ersten Einstellungen", internal=True),
            ZammadArticle(id=4, ticket_id=1, text="Interner Artikel für interne Anhänge.", internal=True),
        ],
    )
    processed_ticket = ZammadTicket(
        id=1,
        group_id=99,
        articles=[
            *initial_ticket.articles,
            ZammadArticle(
                id=5, ticket_id=1, text="Dokumentation von Änderungen\naktuelle Gruppe: AI-Group", internal=True
            ),
        ],
    )
    service.zammad_client.get_ticket = AsyncMock(side_effect=[initial_ticket, processed_ticket])
    triage = TriageResult(
        user_text="Frage",
        category=Category(name="General", auto_publish=True),
        action=Action(name="AI", description="AI", type=ActionTypes.AIAnswer),
        reasoning="reason",
        confidence=1.0,
    )

    with pytest.raises(TicketAlreadyProcessedError):
        await service.execute_action(
            ticket_id=1, triage=triage, answer_result=_answer_result(StaticAnswer(response="Antwort"))
        )

    post_answer_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_action_posts_no_action_note_for_no_answer_possible(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """NoAnswerPossible should document the no-action result internally."""
    settings = settings_factory()
    settings.frontend.feedback.post_internal_note = True
    settings.frontend.base_url = "https://example.com"
    assert settings.triage is not None
    settings.triage.no_action_internal_note = "Kategorie: {category}; Aktion: {action}; Grund: {reason}"
    service, post_answer_mock, _ = _build_action_service(settings)
    feedback_note_mock = cast(AsyncMock, service._post_feedback_internal_note)
    service.langfuse_client = cast(Any, _FakeLangfuseClient(None))
    response = NoAnswerPossible(
        reasoning="Es liegen nicht genug Informationen für eine belastbare Antwort vor, daher kann kein verlässlicher Text erstellt werden."
    )
    triage = TriageResult(
        user_text="Frage",
        session_id="categorization-session",
        category=Category(name="General", auto_publish=False),
        action=Action(name="AI", description="AI", type=ActionTypes.AIAnswer),
        reasoning="reason",
        confidence=1.0,
    )

    await service.execute_action(ticket_id=1, triage=triage, answer_result=_answer_result(response))

    post_answer_mock.assert_awaited_once()
    assert cast(Any, post_answer_mock).await_args.kwargs["internal"] is True
    assert "No answer possible" in cast(Any, post_answer_mock).await_args.kwargs["text"]
    feedback_note_mock.assert_awaited_once_with(
        ticket_id=1,
        user_text="Frage",
        response=response,
        trace_id="fresh-trace-id",
        allow_in_ai_group=False,
        allow_no_answer_internal_note=False,
    )
    assert service.langfuse_client.langfuse_handler.last_trace_id == "fresh-trace-id"
