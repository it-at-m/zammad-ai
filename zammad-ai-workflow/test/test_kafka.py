"""Tests for Kafka event routing and triage invocation."""

import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Protocol, cast
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest
from faststream.exceptions import AckMessage, NackMessage
from faststream.kafka import TestKafkaBroker, Topic
from pydantic import HttpUrl, SecretStr

from app.agent.service import PipelineResult
from app.errors import KafkaPayloadError, TriageCategoryWrongError, TriageError
from app.kafka.broker import _process_ticket_event, build_router
from app.kafka.helper import (
    SESSION_ID_HEADER,
    _handle_processing_exception,
    _republish_retry_event,
    _reschedule_retry_event,
    _restore_ticket_group,
    _sleep_until_retry_after,
)
from app.metrics import KAFKA_EVENTS_TOTAL, KAFKA_TICKET_OUTCOMES_TOTAL, USECASE_TICKET_OUTCOMES_TOTAL
from app.models.answer import AnswerResult, StaticAnswer
from app.models.kafka import Event
from app.models.triage import TriageResult
from app.models.zammad import ZammadArticle, ZammadTicket
from app.settings import ZammadAISettings
from app.settings.answer import AnswerSettings, QdrantSettings
from app.settings.kafka import KafkaSettings
from app.settings.triage import (
    Action,
    ActionTypes,
    Category,
    StringTriagePrompts,
    TriageSettings,
)
from app.settings.usecase import RouterSettings, UseCaseMatch, UseCaseSettings
from app.settings.zammad import ZammadAPISettings, ZammadEAISettings
from app.usecases.registry import UseCaseRegistry
from app.zammad.base import ZammadConnectionError, ZammadRetryableError


class _KafkaSubscriberInspection(Protocol):
    _topics: list[Topic | str]
    _connection_args: dict[str, object]


def create_mock_settings() -> ZammadAISettings:
    """Builds a complete ZammadAISettings object populated with realistic test values for unit tests.

    Temporarily replaces sys.argv to avoid CLI argument parsing during construction.

    Returns:
        ZammadAISettings: Settings populated with zammad, qdrant, kafka, and triage configuration suitable for tests.
    """
    import sys

    # Temporarily replace sys.argv to prevent CLI parsing
    original_argv = sys.argv
    try:
        sys.argv = ["zammad-ai"]  # Only the program name, no arguments
        return ZammadAISettings(
            mode="unittest",
            zammad=ZammadAPISettings(
                base_url=HttpUrl("https://example.com"),
                auth_token=SecretStr("test-token"),
            ),
            answer=AnswerSettings(
                qdrant=QdrantSettings(
                    url=HttpUrl("https://qdrant.example.com"),
                    api_key=SecretStr("test-key"),
                    collection_name="test_collection",
                ),
            ),
            kafka=KafkaSettings(
                broker_url="localhost:9092",
                group_id="test-group",
                topic="test-topic",
            ),
            triage=TriageSettings(
                categories=[Category(name="Test")],
                no_category_name="Test",
                actions=[Action(name="Keine_Aktion", description="No action", type=ActionTypes.NoAction)],
                no_action_name="Keine_Aktion",
                action_rules=[],
                prompts=StringTriagePrompts(),
            ),
        )
    finally:
        sys.argv = original_argv


def _get_counter_value(metric, sample_name: str, labels: dict[str, str] | None = None) -> float:
    for collected_metric in metric.collect():
        for sample in collected_metric.samples:
            if sample.name != sample_name:
                continue
            if labels is not None and sample.labels != labels:
                continue
            return sample.value
    return 0.0


@pytest.fixture
def valid_message() -> dict:
    """Standard valid Kafka event payload used by tests.

    Returns:
        dict: Payload with keys:
            - action: event action (e.g., "created")
            - ticket: ticket identifier (e.g., "3720")
            - status: ticket status (e.g., "new")
            - statusId: status identifier (e.g., "1")
            - anliegenart: request type (e.g., "technischer Bürgersupport")
            - lhmExtId: external identifier (empty string when absent)
    """
    return {
        "action": "created",
        "ticket": "3720",
        "status": "new",
        "statusId": "1",
        "anliegenart": "technischer Bürgersupport",
        "lhmExtId": "",
    }


@pytest.fixture
def mock_agent() -> MagicMock:
    """Create a MagicMock that simulates an AgentService with a preset async `run_ticket` result.

    Returns:
        MagicMock: A mock agent service whose `run_ticket` is an AsyncMock returning a
        PipelineResult whose triage is a TriageResult with a Category(name="Test"),
        Action(name="Keine_Aktion", description="No action", type=ActionTypes.NoAction),
        reasoning "Test reasoning", and confidence 0.95.
    """
    agent = MagicMock()
    # Provide a zammad_client that returns a ticket when asked (router will call get_ticket)
    agent.zammad_client = MagicMock()
    agent.zammad_client.get_ticket = AsyncMock(
        return_value=ZammadTicket(id=3720, articles=[ZammadArticle(id=1, ticket_id=3720, text="msg")])
    )
    agent.zammad_client.update_ticket_group = AsyncMock()
    # Make run_ticket return an async mock that returns a PipelineResult
    triage_result = TriageResult(
        user_text="",
        category=Category(name="Test"),
        action=Action(name="Keine_Aktion", description="No action", type=ActionTypes.NoAction),
        reasoning="Test reasoning",
        confidence=0.95,
    )
    agent.run_ticket = AsyncMock(
        return_value=PipelineResult(
            triage=triage_result,
            answer=AnswerResult(response=StaticAnswer(response="answer"), trace_id=None),
        )
    )
    return agent


@pytest.fixture
def mock_action_service() -> MagicMock:
    """Create a MagicMock that simulates an ActionService with an async `execute_action`."""
    action_service = MagicMock()
    action_service.execute_action = AsyncMock()
    return action_service


@pytest.fixture
def mock_registry(
    mock_agent: MagicMock,
    mock_action_service: MagicMock,
) -> Callable[[ZammadAISettings], UseCaseRegistry]:
    """Provide a factory for a mock usecase registry with one mocked runtime per configured usecase.

    Returns:
        factory (Callable[[ZammadAISettings], UseCaseRegistry]): A callable that accepts settings and
        returns a registry-like object whose `runtimes` map every configured usecase name to a
        runtime exposing the mocked triage and action services.
    """

    def _factory(settings: ZammadAISettings) -> UseCaseRegistry:
        """Create a mock registry for the given settings.

        Parameters:
            settings (ZammadAISettings): Settings whose `usecases` define the runtime names.

        Returns:
            UseCaseRegistry: A registry-like object with one mocked runtime per configured usecase.
        """
        return cast(
            UseCaseRegistry,
            SimpleNamespace(
                runtimes={
                    usecase.name: SimpleNamespace(
                        settings=settings,
                        agent_service=mock_agent,
                        action_service=mock_action_service,
                    )
                    for usecase in settings.usecases
                }
            ),
        )

    return _factory


@pytest.mark.asyncio
async def test_event_handler_valid_message(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Verifies that a valid Kafka message causes the triage service to be invoked with the ticket ID from the message.

    Publishes a message to the router's broker configured with a usecase matching the message's request type and asserts that `run_ticket` is called once with `id=3720`.
    """
    settings = settings_factory()
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    async with TestKafkaBroker(router.broker) as test_broker:
        message = kafka_message_factory()
        await test_broker.publish(topic=settings.kafka.topic, message=message)
        # Verify the triage was called with the correct ticket ID
        assert mock_agent.run_ticket.call_count == 1
        called_ticket = mock_agent.run_ticket.call_args.kwargs.get("ticket")
        assert called_ticket is not None and called_ticket.id == 3720


@pytest.mark.asyncio
async def test_event_handler_routes_event_to_matching_usecase(
    mock_agent: MagicMock,
    mock_action_service: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Usecase match rules route events to the runtime of the matching usecase."""
    settings = settings_factory().model_copy(
        update={
            "usecases": [
                UseCaseSettings(
                    name="example-usecase",
                    match=[UseCaseMatch(request_type="example-request", action="ticket_created")],
                )
            ]
        }
    )
    mock_agent.zammad_client.get_ticket = AsyncMock(
        return_value=ZammadTicket(id=747, articles=[ZammadArticle(id=1, ticket_id=747, text="msg")])
    )
    router, _ = build_router(settings=settings, registry=mock_registry(settings))

    async with TestKafkaBroker(router.broker) as test_broker:
        await test_broker.publish(
            topic=settings.kafka.topic,
            message={
                "action": "ticket_created",
                "ticket": "747",
                "status": "new",
                "statusId": "1",
                "anliegenart": "example-request",
                "lhmExtId": "",
            },
        )

    mock_agent.run_ticket.assert_called_once()


@pytest.mark.asyncio
async def test_event_handler_drops_events_for_sole_usecase_without_match_rules(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    caplog,
) -> None:
    """A sole usecase without match rules must match no event."""
    settings = settings_factory().model_copy(update={"usecases": [UseCaseSettings(name="default")]})
    router, _ = build_router(settings=settings, registry=mock_registry(settings))

    async with TestKafkaBroker(router.broker) as test_broker:
        with caplog.at_level("INFO"):
            await test_broker.publish(topic=settings.kafka.topic, message=kafka_message_factory())

    assert "Skipping Kafka event that matched no configured usecase." in caplog.text
    mock_agent.run_ticket.assert_not_called()


@pytest.mark.asyncio
async def test_event_handler_logs_and_acks_unmatched_event_with_skip_policy(
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    caplog,
) -> None:
    """Events that match no usecase must be acknowledged with an explicit skip log."""
    settings = settings_factory().model_copy(
        update={
            "usecases": [
                UseCaseSettings(
                    name="example-usecase",
                    match=[UseCaseMatch(request_type="example-request", action="ticket_created")],
                )
            ]
        }
    )
    router, _ = build_router(settings=settings, registry=mock_registry(settings))

    async with TestKafkaBroker(router.broker) as test_broker:
        with caplog.at_level("INFO"):
            await test_broker.publish(
                topic=settings.kafka.topic,
                message={
                    "action": "ticket_created",
                    "ticket": "747",
                    "status": "new",
                    "statusId": "1",
                    "anliegenart": "Unbekanntes Anliegen",
                    "lhmExtId": "",
                },
            )

    assert "Skipping Kafka event that matched no configured usecase." in caplog.text
    mock_agent.run_ticket.assert_not_called()


@pytest.mark.asyncio
async def test_event_handler_records_single_outcome_for_unmatched_event_with_error_policy(
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    caplog,
) -> None:
    """With the error policy, an unmatched event must be dropped and counted exactly once."""
    settings = settings_factory(
        router=RouterSettings(unmatched_policy="error"),
        usecases=[
            UseCaseSettings(
                name="example-usecase",
                match=[UseCaseMatch(request_type="example-request", action="ticket_created")],
            )
        ],
    )
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    labels = {"category": "unknown", "action_type": "unknown", "outcome": "skipped_unmatched_usecase"}
    baseline = _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels)

    async with TestKafkaBroker(router.broker) as test_broker:
        with caplog.at_level("ERROR"):
            await test_broker.publish(
                topic=settings.kafka.topic,
                message={
                    "action": "ticket_created",
                    "ticket": "747",
                    "status": "new",
                    "statusId": "1",
                    "anliegenart": "Unbekanntes Anliegen",
                    "lhmExtId": "",
                },
            )

    mock_agent.run_ticket.assert_not_called()
    assert "Dropping Kafka event with an unresolvable usecase." in caplog.text
    assert (
        _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels) == baseline + 1
    )


@pytest.mark.asyncio
async def test_event_handler_ack_on_already_processed_ticket(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Tickets already in the AI group should be dropped before triage or writes."""
    settings = settings_factory()
    settings.zammad.ai_ticket_group_id = 99
    settings.zammad.ai_ticket_group_name = "AI-Group"
    router, event_handler = build_router(settings=settings, registry=mock_registry(settings))
    mock_agent.zammad_client.get_ticket = AsyncMock(
        return_value=ZammadTicket(
            id=3720,
            group_id=99,
            articles=[
                ZammadArticle(id=1, ticket_id=3720, text="Inhalt des Anliegens", internal=False),
                ZammadArticle(id=2, ticket_id=3720, text="Eingang Ihres Anliegens", internal=False),
                ZammadArticle(id=3, ticket_id=3720, text="Dokumentation von ersten Einstellungen", internal=True),
                ZammadArticle(id=4, ticket_id=3720, text="Interner Artikel für interne Anhänge.", internal=True),
                ZammadArticle(
                    id=5,
                    ticket_id=3720,
                    text="Dokumentation von Änderungen\naktuelle Gruppe: AI-Group",
                    internal=True,
                ),
            ],
        )
    )

    async with TestKafkaBroker(router.broker) as test_broker:
        message = kafka_message_factory()
        await test_broker.publish(topic=settings.kafka.topic, message=message)

    mock_agent.run_ticket.assert_not_called()
    mock_agent.zammad_client.update_ticket_group.assert_not_called()


@pytest.mark.asyncio
async def test_event_handler_processes_already_processed_ticket_when_duplicate_detection_disabled(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Duplicate detection can be disabled without blocking triage."""
    settings = settings_factory()
    settings.zammad.ai_ticket_group_id = 99
    settings.zammad.ai_ticket_group_name = "AI-Group"
    settings.zammad.duplicate_detection_enabled = False
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    mock_agent.zammad_client.get_ticket = AsyncMock(
        return_value=ZammadTicket(
            id=3720,
            group_id=99,
            articles=[
                ZammadArticle(id=1, ticket_id=3720, text="Inhalt des Anliegens", internal=False),
                ZammadArticle(id=2, ticket_id=3720, text="Eingang Ihres Anliegens", internal=False),
                ZammadArticle(id=3, ticket_id=3720, text="Dokumentation von ersten Einstellungen", internal=True),
                ZammadArticle(id=4, ticket_id=3720, text="Interner Artikel für interne Anhänge.", internal=True),
                ZammadArticle(
                    id=5,
                    ticket_id=3720,
                    text="Dokumentation von Änderungen\naktuelle Gruppe: AI-Group",
                    internal=True,
                ),
            ],
        )
    )

    async with TestKafkaBroker(router.broker) as test_broker:
        message = kafka_message_factory()
        await test_broker.publish(topic=settings.kafka.topic, message=message)

    mock_agent.run_ticket.assert_called_once()


@pytest.mark.asyncio
async def test_event_handler_passes_original_group_context_for_eai_self_move(
    mock_agent: MagicMock,
    mock_action_service: MagicMock,
) -> None:
    """The EAI flow should preserve the original group when handing off to the action service."""
    settings = create_mock_settings()
    settings = settings.model_copy(
        update={
            "zammad": ZammadEAISettings(
                base_url=HttpUrl("https://example.com"),
                eai_url=HttpUrl("https://example.com/api/v1"),
                oauth2_client_id="client-id",
                oauth2_client_secret=SecretStr("client-secret"),
                oauth2_token_url=HttpUrl("https://example.com/oauth/token"),
            )
        }
    )
    settings.zammad.ai_ticket_group_id = 99
    settings.zammad.ai_ticket_group_name = "AI-Group"
    initial_ticket = ZammadTicket(
        id=3720,
        group_id=31,
        group_name="Sales",
        articles=[
            ZammadArticle(id=1, ticket_id=3720, text="Inhalt des Anliegens", internal=False),
            ZammadArticle(id=2, ticket_id=3720, text="Eingang Ihres Anliegens", internal=False),
            ZammadArticle(id=3, ticket_id=3720, text="Dokumentation von ersten Einstellungen", internal=True),
            ZammadArticle(id=4, ticket_id=3720, text="Interner Artikel für interne Anhänge.", internal=True),
        ],
    )
    moved_ticket = initial_ticket.model_copy(update={"group_id": 99, "group_name": "AI-Group"})
    mock_agent.zammad_client.get_ticket = AsyncMock(side_effect=[initial_ticket, moved_ticket])

    await _process_ticket_event(
        settings=settings,
        agent_service=mock_agent,
        action_service=mock_action_service,
        event=Event.model_validate(
            {
                "action": "created",
                "ticket": "3720",
                "status": "new",
                "statusId": "1",
                "anliegenart": "technischer Bürgersupport",
                "lhmExtId": "",
            }
        ),
        group_state={},
        record_processed_event=False,
    )

    mock_agent.zammad_client.update_ticket_group.assert_awaited_once_with(ticket_id=3720, group_id=99)
    cast(AsyncMock, mock_action_service.execute_action).assert_awaited_once()
    kwargs = cast(dict[str, object], mock_action_service.execute_action.await_args.kwargs)
    assert kwargs["original_group_id"] == 31
    assert kwargs["original_group_name"] == "Sales"


@pytest.mark.asyncio
async def test_event_handler_with_requestType_alias(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Test event handler accepts requestType as alias for anliegenart."""
    settings = settings_factory()
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    async with TestKafkaBroker(router.broker) as test_broker:
        message = kafka_message_factory()
        # Use alias instead of anliegenart
        message.pop("anliegenart", None)
        message["requestType"] = "technischer Bürgersupport"
        await test_broker.publish(topic=settings.kafka.topic, message=message)
        # Verify the triage was called with the correct ticket ID
        assert mock_agent.run_ticket.call_count == 1
        called_ticket = mock_agent.run_ticket.call_args.kwargs.get("ticket")
        assert called_ticket is not None and called_ticket.id == 3720


@pytest.mark.asyncio
async def test_event_handler_invalid_message_format(
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Malformed payloads should be treated as permanent payload errors and dropped."""
    settings = settings_factory()
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    async with TestKafkaBroker(router.broker) as test_broker:
        # Missing required fields
        invalid_message: dict = {
            "action": "created",
            # Missing required fields: ticket, status, statusId, request_type
        }
        await test_broker.publish(topic=settings.kafka.topic, message=invalid_message)

    mock_agent.run_ticket.assert_not_called()


@pytest.mark.asyncio
async def test_event_handler_routes_event_matching_any_match_rule(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Verify the event handler invokes triage when the message matches any of a usecase's match rules.

    Publishes a Kafka message with `anliegenart` set to "general support" while the usecase defines match rules for ["technischer Bürgersupport", "general support"], and asserts `run_ticket` was called with `id=3720`.
    """
    settings = settings_factory().model_copy(
        update={
            "usecases": [
                UseCaseSettings(
                    name="default",
                    match=[
                        UseCaseMatch(request_type="technischer Bürgersupport"),
                        UseCaseMatch(request_type="general support"),
                    ],
                )
            ]
        }
    )
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    async with TestKafkaBroker(router.broker) as test_broker:
        message = kafka_message_factory(anliegenart="general support")
        await test_broker.publish(topic=settings.kafka.topic, message=message)
        # Verify the triage was called with the correct ticket ID
        assert mock_agent.run_ticket.call_count == 1
        called_ticket = mock_agent.run_ticket.call_args.kwargs.get("ticket")
        assert called_ticket is not None and called_ticket.id == 3720


@pytest.mark.asyncio
async def test_event_handler_counts_processed_main_events(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Only main-topic events routed to a usecase should increment the ingress counter."""
    baseline = _get_counter_value(KAFKA_EVENTS_TOTAL, "zammad_ai_kafka_events_total")
    settings = settings_factory()
    router, _ = build_router(settings=settings, registry=mock_registry(settings))

    async with TestKafkaBroker(router.broker) as test_broker:
        await test_broker.publish(topic=settings.kafka.topic, message=kafka_message_factory())

    assert mock_agent.run_ticket.call_count == 1
    assert _get_counter_value(KAFKA_EVENTS_TOTAL, "zammad_ai_kafka_events_total") == baseline + 1


@pytest.mark.asyncio
async def test_event_handler_does_not_count_unmatched_events(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Unmatched main-topic events should not increment the ingress counter."""
    baseline = _get_counter_value(KAFKA_EVENTS_TOTAL, "zammad_ai_kafka_events_total")
    settings = settings_factory()
    router, _ = build_router(settings=settings, registry=mock_registry(settings))

    async with TestKafkaBroker(router.broker) as test_broker:
        await test_broker.publish(
            topic=settings.kafka.topic,
            message=kafka_message_factory(anliegenart="anderer Support"),
        )

    mock_agent.run_ticket.assert_not_called()
    assert _get_counter_value(KAFKA_EVENTS_TOTAL, "zammad_ai_kafka_events_total") == baseline


@pytest.mark.asyncio
async def test_retry_event_handler_does_not_count_main_event_metric(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Retry-topic events should not increment the main ingress counter."""
    baseline = _get_counter_value(KAFKA_EVENTS_TOTAL, "zammad_ai_kafka_events_total")
    settings = settings_factory()
    router, _ = build_router(settings=settings, registry=mock_registry(settings))

    async with TestKafkaBroker(router.broker) as test_broker:
        await test_broker.publish(
            topic=settings.kafka.retry_topic,
            message=kafka_message_factory(),
            headers={"retry_count": "1"},
        )

    assert mock_agent.run_ticket.call_count == 1
    assert _get_counter_value(KAFKA_EVENTS_TOTAL, "zammad_ai_kafka_events_total") == baseline


@pytest.mark.asyncio
async def test_retry_event_handler_processes_ticket_in_ai_group(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_action_service: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Retry-topic events should not be dropped just because the ticket is already in the AI group."""
    settings = settings_factory()
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    mock_agent.zammad_client.get_ticket = AsyncMock(
        return_value=ZammadTicket(
            id=3720,
            group_id=99,
            group_name="AI-Group",
            articles=[
                ZammadArticle(id=1, ticket_id=3720, text="Inhalt des Anliegens", internal=False),
                ZammadArticle(id=2, ticket_id=3720, text="Eingang Ihres Anliegens", internal=False),
            ],
        )
    )

    async with TestKafkaBroker(router.broker) as test_broker:
        await test_broker.publish(
            topic=settings.kafka.retry_topic,
            message=kafka_message_factory(),
            headers={"retry_count": "1"},
        )

    mock_agent.run_ticket.assert_called_once()
    cast(AsyncMock, mock_action_service.execute_action).assert_awaited_once()


@pytest.mark.asyncio
async def test_retry_event_handler_processes_ticket_with_existing_no_answer_note(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_action_service: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Retry-topic events must not be dropped when a previous attempt already posted the no-answer note."""
    settings = settings_factory()
    settings.zammad.ai_ticket_group_id = 99
    settings.zammad.ai_ticket_group_name = "AI-Group"
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    mock_agent.zammad_client.get_ticket = AsyncMock(
        return_value=ZammadTicket(
            id=3720,
            group_id=99,
            group_name="AI-Group",
            articles=[
                ZammadArticle(id=1, ticket_id=3720, text="Inhalt des Anliegens", internal=False),
                ZammadArticle(id=2, ticket_id=3720, text="Eingang Ihres Anliegens", internal=False),
                ZammadArticle(
                    id=3,
                    ticket_id=3720,
                    text="No answer possible. Explanation: insufficient data.",
                    internal=True,
                    subject="No answer generation possible",
                ),
            ],
        )
    )

    async with TestKafkaBroker(router.broker) as test_broker:
        await test_broker.publish(
            topic=settings.kafka.retry_topic,
            message=kafka_message_factory(),
            headers={"retry_count": "1"},
        )

    mock_agent.run_ticket.assert_called_once()
    cast(AsyncMock, mock_action_service.execute_action).assert_awaited_once()
    kwargs = cast(dict[str, object], mock_action_service.execute_action.await_args.kwargs)
    assert kwargs["allow_no_answer_internal_note"] is True


@pytest.mark.asyncio
async def test_event_handler_case_sensitive_request_type(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    caplog,
) -> None:
    """Test that usecase match rules match request types case sensitively."""
    settings = settings_factory()
    router, event_handler = build_router(settings=settings, registry=mock_registry(settings))
    async with TestKafkaBroker(router.broker) as test_broker:
        message = kafka_message_factory(anliegenart="TECHNISCHER BÜRGERSUPPORT")
        with caplog.at_level("INFO"):
            await test_broker.publish(topic=settings.kafka.topic, message=message)
        assert "Skipping Kafka event that matched no configured usecase." in caplog.text
        # Verify triage was NOT called for case mismatch
        mock_agent.run_ticket.assert_not_called()


@pytest.mark.asyncio
async def test_event_handler_ack_on_retryable_typed_error_after_republish(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retryable typed triage errors must be republished and then acknowledged."""
    settings = settings_factory()
    router, event_handler = build_router(settings=settings, registry=mock_registry(settings))
    mock_agent.run_ticket.side_effect = TriageError("retryable triage", retryable=True)
    publish_mock = AsyncMock()
    fixed_now = 1_000.0
    expected_retry_after = str(int((fixed_now + settings.kafka.retry_delay_seconds) * 1000))
    monkeypatch.setattr("app.kafka.helper.time.time", lambda: fixed_now)
    monkeypatch.setattr(router.broker, "publish", publish_mock)

    event = Event.model_validate(kafka_message_factory())
    with pytest.raises(AckMessage):
        await event_handler(event=event)

    publish_mock.assert_awaited_once()
    assert publish_mock.await_args is not None
    assert publish_mock.await_args.kwargs["topic"] == settings.kafka.retry_topic
    assert publish_mock.await_args.kwargs["message"]["ticket"] == "3720"
    assert publish_mock.await_args.kwargs["headers"]["retry_after"] == expected_retry_after
    assert publish_mock.await_args.kwargs["headers"]["retry_count"] == "1"
    assert UUID(publish_mock.await_args.kwargs["headers"][SESSION_ID_HEADER]).version == 4


@pytest.mark.asyncio
async def test_event_handler_republishes_retryable_error_to_configured_retry_topic(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retryable failures from the main topic must be republished to the configured retry topic."""
    settings = settings_factory()
    settings.kafka.retry_topic = "custom-retry-topic"
    settings.kafka.retry_delay_seconds = 30
    router, event_handler = build_router(settings=settings, registry=mock_registry(settings))
    mock_agent.run_ticket.side_effect = TriageError("retryable triage", retryable=True)
    publish_mock = AsyncMock()
    fixed_now = 1_000.0
    expected_retry_after = str(int((fixed_now + settings.kafka.retry_delay_seconds) * 1000))
    monkeypatch.setattr("app.kafka.helper.time.time", lambda: fixed_now)
    monkeypatch.setattr(router.broker, "publish", publish_mock)

    event = Event.model_validate(kafka_message_factory())
    with pytest.raises(AckMessage):
        await event_handler(event=event)

    publish_mock.assert_awaited_once()
    assert publish_mock.await_args is not None
    assert publish_mock.await_args.kwargs["topic"] == "custom-retry-topic"
    assert publish_mock.await_args.kwargs["message"]["ticket"] == "3720"
    assert publish_mock.await_args.kwargs["headers"]["retry_after"] == expected_retry_after
    assert publish_mock.await_args.kwargs["headers"]["retry_count"] == "1"


@pytest.mark.asyncio
async def test_event_handler_republishes_retryable_payload_error(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retryable Kafka payload errors from processing should still go through retry handling."""
    settings = settings_factory()
    router, event_handler = build_router(settings=settings, registry=mock_registry(settings))
    mock_agent.zammad_client.get_ticket.side_effect = ZammadConnectionError("temporary outage")
    publish_mock = AsyncMock()
    fixed_now = 1_000.0
    expected_retry_after = str(int((fixed_now + settings.kafka.retry_delay_seconds) * 1000))
    monkeypatch.setattr("app.kafka.helper.time.time", lambda: fixed_now)
    monkeypatch.setattr(router.broker, "publish", publish_mock)

    event = Event.model_validate(kafka_message_factory())
    with pytest.raises(AckMessage):
        await event_handler(event=event)

    publish_mock.assert_awaited_once()
    assert publish_mock.await_args is not None
    assert publish_mock.await_args.kwargs["topic"] == settings.kafka.retry_topic
    assert publish_mock.await_args.kwargs["message"]["ticket"] == "3720"
    assert publish_mock.await_args.kwargs["headers"]["retry_after"] == expected_retry_after
    assert publish_mock.await_args.kwargs["headers"]["retry_count"] == "1"
    mock_agent.run_ticket.assert_not_called()


@pytest.mark.asyncio
async def test_event_handler_stops_retrying_after_max_attempts(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retryable failures must be dropped once the retry limit is reached."""
    settings = settings_factory()
    settings.kafka.max_retry_attempts = 0
    router, event_handler = build_router(settings=settings, registry=mock_registry(settings))
    mock_agent.run_ticket.side_effect = TriageError("retryable triage", retryable=True)

    publish_mock = AsyncMock()
    monkeypatch.setattr(router.broker, "publish", publish_mock)

    event = Event.model_validate(kafka_message_factory())
    with pytest.raises(AckMessage):
        await event_handler(event=event)

    publish_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_retry_sleep_chunks_delays_above_poll_interval(
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry sleeps should be bounded to half the configured retry delay."""
    settings = settings_factory()
    fixed_now = 1_000.0
    retry_after_ms = int((fixed_now + 600.0) * 1000)
    sleep_mock = AsyncMock()
    time_mock = MagicMock(side_effect=[fixed_now, fixed_now + 150.0])
    monkeypatch.setattr("app.kafka.helper.time.time", time_mock)
    monkeypatch.setattr("app.kafka.helper.asyncio.sleep", sleep_mock)

    remaining_delay_seconds = await _sleep_until_retry_after(
        str(retry_after_ms),
        retry_delay_seconds=settings.kafka.retry_delay_seconds,
    )

    sleep_mock.assert_awaited_once()
    assert sleep_mock.await_args is not None
    assert sleep_mock.await_args.args[0] == pytest.approx(150.0)
    assert remaining_delay_seconds == pytest.approx(450.0)


@pytest.mark.asyncio
async def test_retry_event_handler_reschedules_long_waits_after_half_retry_window(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry consumer should bound long waits and requeue the remainder."""
    settings = settings_factory()
    settings.kafka.retry_delay_seconds = 60
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    retry_handler = next(
        call.handler._original_call
        for subscriber in router.broker.subscribers
        for call in subscriber.calls
        if getattr(call.handler._original_call, "__name__", "") == "retry_event_handler"
    )

    fixed_now = 1_000.0
    retry_after_ms = int((fixed_now + 120.0) * 1000)
    sleep_mock = AsyncMock()
    reschedule_mock = AsyncMock()
    time_mock = MagicMock(side_effect=[fixed_now, fixed_now + 30.0])
    monkeypatch.setattr("app.kafka.helper.time.time", time_mock)
    monkeypatch.setattr("app.kafka.helper.asyncio.sleep", sleep_mock)
    monkeypatch.setattr("app.kafka.broker._reschedule_retry_event", reschedule_mock)

    with pytest.raises(AckMessage):
        await retry_handler(
            event=Event.model_validate(kafka_message_factory()),
            retry_after=str(retry_after_ms),
            original_group_id=None,
            retry_count="1",
        )

    sleep_mock.assert_awaited_once()
    assert sleep_mock.await_args is not None
    assert sleep_mock.await_args.args[0] == pytest.approx(30.0)
    reschedule_mock.assert_awaited_once()
    assert reschedule_mock.await_args is not None
    assert reschedule_mock.await_args.kwargs["broker"] is router.broker
    assert reschedule_mock.await_args.kwargs["settings"] is settings
    assert reschedule_mock.await_args.kwargs["retry_count"] == 1
    assert reschedule_mock.await_args.kwargs["remaining_delay_seconds"] == pytest.approx(90.0)
    mock_agent.run_ticket.assert_not_called()


@pytest.mark.asyncio
async def test_reschedule_retry_event_keeps_retry_count(
    kafka_message_factory: Callable[..., dict[str, str]],
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rescheduling a retry event should preserve the retry count and target the retry topic."""
    settings = settings_factory()
    broker = AsyncMock()
    fixed_now = 1_000.0
    monkeypatch.setattr("app.kafka.helper.time.time", lambda: fixed_now)
    event = Event.model_validate(kafka_message_factory())

    await _reschedule_retry_event(
        broker=broker,
        settings=settings,
        event=event,
        original_group_id=17,
        retry_count=2,
        remaining_delay_seconds=301.0,
        session_id="session-abc",
    )

    broker.publish.assert_awaited_once()
    assert broker.publish.await_args is not None
    assert broker.publish.await_args.kwargs["topic"] == settings.kafka.retry_topic
    assert broker.publish.await_args.kwargs["headers"]["retry_after"] == str(int((fixed_now + 301.0) * 1000))
    assert broker.publish.await_args.kwargs["headers"]["retry_count"] == "2"
    assert broker.publish.await_args.kwargs["headers"]["original_group_id"] == "17"
    assert broker.publish.await_args.kwargs["headers"][SESSION_ID_HEADER] == "session-abc"


@pytest.mark.asyncio
async def test_retry_limit_restores_original_group(
    kafka_message_factory: Callable[..., dict[str, str]],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """When the retry limit is reached, the ticket should be moved back to its original group."""
    settings = settings_factory()
    assert settings.triage is not None
    settings.kafka.max_retry_attempts = 1
    broker = AsyncMock()
    zammad_client = AsyncMock()
    zammad_client.get_ticket_metadata = AsyncMock(
        return_value=ZammadTicket(id=3720, group_id=99, pending_time="2026-10-05T07:35:41.000Z", articles=[])
    )
    event = Event.model_validate(kafka_message_factory())

    with pytest.raises(AckMessage):
        await _handle_processing_exception(
            TriageError("retryable triage", retryable=True),
            ticket_id=3720,
            category_wrong_retry_confidence_threshold=settings.triage.category_wrong_retry_confidence_threshold,
            broker=broker,
            settings=settings,
            zammad_client=zammad_client,
            event=event,
            original_group_id=17,
            retry_count=1,
        )

    zammad_client.update_ticket_group.assert_awaited_once_with(
        ticket_id=3720,
        group_id=17,
        pending_time="2026-10-05T07:35:41.000Z",
    )
    broker.publish.assert_not_awaited()


@pytest.mark.asyncio
async def test_restore_ticket_group_uses_metadata_without_articles() -> None:
    """Restoration should not depend on article retrieval when metadata is sufficient."""
    zammad_client = AsyncMock()
    zammad_client.get_ticket = AsyncMock(side_effect=AssertionError("get_ticket should not be called"))
    zammad_client.get_ticket_metadata = AsyncMock(
        return_value=ZammadTicket(id=3720, group_id=99, pending_time="2026-10-05T07:35:41.000Z", articles=[])
    )

    await _restore_ticket_group(
        zammad_client=zammad_client,
        ticket_id=3720,
        group_id=17,
        handler_stage="restore_ticket_group",
        log_message="Moved ticket back to original group",
    )

    zammad_client.get_ticket_metadata.assert_awaited_once_with(3720)
    zammad_client.get_ticket.assert_not_awaited()
    zammad_client.update_ticket_group.assert_awaited_once_with(
        ticket_id=3720,
        group_id=17,
        pending_time="2026-10-05T07:35:41.000Z",
    )


@pytest.mark.asyncio
async def test_restore_ticket_group_skips_when_ticket_left_expected_group() -> None:
    """The restore is skipped when the ticket is no longer in the AI group it was moved into."""
    zammad_client = AsyncMock()
    zammad_client.get_ticket_metadata = AsyncMock(
        return_value=ZammadTicket(id=3720, group_id=17, pending_time="2026-10-05T07:35:41.000Z", articles=[])
    )

    await _restore_ticket_group(
        zammad_client=zammad_client,
        ticket_id=3720,
        group_id=17,
        handler_stage="restore_ticket_group",
        log_message="Moved ticket back to original group",
        expected_group_id=99,
    )

    zammad_client.update_ticket_group.assert_not_awaited()


@pytest.mark.asyncio
async def test_restore_ticket_group_runs_when_ticket_still_in_expected_group() -> None:
    """The restore proceeds when the ticket is still in the expected AI group."""
    zammad_client = AsyncMock()
    zammad_client.get_ticket_metadata = AsyncMock(
        return_value=ZammadTicket(id=3720, group_id=99, pending_time="2026-10-05T07:35:41.000Z", articles=[])
    )

    await _restore_ticket_group(
        zammad_client=zammad_client,
        ticket_id=3720,
        group_id=17,
        handler_stage="restore_ticket_group",
        log_message="Moved ticket back to original group",
        expected_group_id=99,
    )

    zammad_client.update_ticket_group.assert_awaited_once_with(
        ticket_id=3720,
        group_id=17,
        pending_time="2026-10-05T07:35:41.000Z",
    )


@pytest.mark.asyncio
async def test_restore_ticket_group_runs_when_current_group_unknown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A missing current group id is treated as unknown and must not skip the restore."""
    zammad_client = AsyncMock()
    zammad_client.get_ticket_metadata = AsyncMock(
        return_value=ZammadTicket(id=3720, group_id=None, pending_time="2026-10-05T07:35:41.000Z", articles=[])
    )

    with caplog.at_level(logging.WARNING, logger="zammad-ai.kafka.helper"):
        await _restore_ticket_group(
            zammad_client=zammad_client,
            ticket_id=3720,
            group_id=17,
            handler_stage="restore_ticket_group",
            log_message="Moved ticket back to original group",
            expected_group_id=99,
        )

    zammad_client.update_ticket_group.assert_awaited_once_with(
        ticket_id=3720,
        group_id=17,
        pending_time="2026-10-05T07:35:41.000Z",
    )
    assert "Proceeding with restore because the current group is unknown" in caplog.text


@pytest.mark.asyncio
async def test_restore_ticket_group_retries_transient_errors_with_backoff(
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient Zammad failures while restoring the group are retried with exponential backoff."""
    settings = settings_factory(valid_request_types=["technischer Bürgersupport"])
    settings.kafka.group_restore_retry_attempts = 2
    settings.kafka.group_restore_retry_delay_seconds = 5.0
    zammad_client = AsyncMock()
    zammad_client.get_ticket_metadata = AsyncMock(
        return_value=ZammadTicket(id=3720, group_id=99, pending_time="2026-10-05T07:35:41.000Z", articles=[])
    )
    zammad_client.update_ticket_group = AsyncMock(side_effect=[ZammadRetryableError("boom"), None])
    sleep_mock = AsyncMock()
    monkeypatch.setattr("app.kafka.helper.asyncio.sleep", sleep_mock)

    await _restore_ticket_group(
        zammad_client=zammad_client,
        ticket_id=3720,
        group_id=17,
        handler_stage="restore_ticket_group",
        log_message="Moved ticket back to original group",
        retry_attempts=settings.kafka.group_restore_retry_attempts,
        retry_delay_seconds=settings.kafka.group_restore_retry_delay_seconds,
    )

    sleep_mock.assert_awaited_once_with(5.0)
    assert zammad_client.update_ticket_group.await_count == 2


@pytest.mark.asyncio
async def test_restore_ticket_group_raises_after_retry_attempts_exhausted(
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The group restore escalates to the retry topic only after all configured attempts failed."""
    settings = settings_factory(valid_request_types=["technischer Bürgersupport"])
    settings.kafka.group_restore_retry_attempts = 1
    settings.kafka.group_restore_retry_delay_seconds = 5.0
    zammad_client = AsyncMock()
    zammad_client.get_ticket_metadata = AsyncMock(
        return_value=ZammadTicket(id=3720, group_id=99, pending_time="2026-10-05T07:35:41.000Z", articles=[])
    )
    zammad_client.update_ticket_group = AsyncMock(side_effect=ZammadRetryableError("boom"))
    sleep_mock = AsyncMock()
    monkeypatch.setattr("app.kafka.helper.asyncio.sleep", sleep_mock)

    with pytest.raises(KafkaPayloadError):
        await _restore_ticket_group(
            zammad_client=zammad_client,
            ticket_id=3720,
            group_id=17,
            handler_stage="restore_ticket_group",
            log_message="Moved ticket back to original group",
            retry_attempts=settings.kafka.group_restore_retry_attempts,
            retry_delay_seconds=settings.kafka.group_restore_retry_delay_seconds,
        )

    sleep_mock.assert_awaited_once_with(5.0)
    assert zammad_client.update_ticket_group.await_count == 2


@pytest.mark.asyncio
async def test_retry_limit_counts_aborted_with_error(
    kafka_message_factory: Callable[..., dict[str, str]],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Final retry aborts should increment the aborted-with-error counter."""
    labels = {"category": "Test", "action_type": "no_action", "outcome": "aborted_with_error"}
    baseline = _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels)
    settings = settings_factory()
    assert settings.triage is not None
    settings.kafka.max_retry_attempts = 1
    broker = AsyncMock()
    zammad_client = AsyncMock()
    event = Event.model_validate(kafka_message_factory())

    with pytest.raises(AckMessage):
        await _handle_processing_exception(
            TriageError("retryable triage", retryable=True),
            ticket_id=3720,
            category_wrong_retry_confidence_threshold=settings.triage.category_wrong_retry_confidence_threshold,
            broker=broker,
            settings=settings,
            zammad_client=zammad_client,
            event=event,
            original_group_id=None,
            retry_count=1,
            category="Test",
            action_type="NoAction",
        )

    assert (
        _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels) == baseline + 1
    )


@pytest.mark.asyncio
async def test_intermediate_retry_does_not_count_aborted_with_error(
    kafka_message_factory: Callable[..., dict[str, str]],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Intermediate retries should not increment the aborted-with-error counter."""
    labels = {"category": "unknown", "action_type": "unknown", "outcome": "aborted_with_error"}
    baseline = _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels)
    settings = settings_factory()
    assert settings.triage is not None
    settings.kafka.max_retry_attempts = 2
    broker = AsyncMock()
    zammad_client = AsyncMock()
    event = Event.model_validate(kafka_message_factory())

    with pytest.raises(AckMessage):
        await _handle_processing_exception(
            TriageError("retryable triage", retryable=True),
            ticket_id=3720,
            category_wrong_retry_confidence_threshold=settings.triage.category_wrong_retry_confidence_threshold,
            broker=broker,
            settings=settings,
            zammad_client=zammad_client,
            event=event,
            original_group_id=None,
            retry_count=1,
        )

    assert _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels) == baseline


@pytest.mark.asyncio
async def test_retry_event_handler_uses_exponential_backoff(
    kafka_message_factory: Callable[..., dict[str, str]],
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry republishing should increase the delay for each completed retry."""
    settings = settings_factory()
    settings.kafka.retry_delay_seconds = 30
    settings.kafka.max_retry_attempts = 5
    fixed_now = 1_000.0
    expected_retry_after = str(int((fixed_now + settings.kafka.retry_delay_seconds * 4) * 1000))
    monkeypatch.setattr("app.kafka.helper.time.time", lambda: fixed_now)
    broker = AsyncMock()
    event = Event.model_validate(kafka_message_factory())

    await _republish_retry_event(
        broker=broker,
        settings=settings,
        event=event,
        original_group_id=None,
        retry_count=2,
    )

    broker.publish.assert_awaited_once()
    assert broker.publish.await_args is not None
    assert broker.publish.await_args.kwargs["headers"]["retry_after"] == expected_retry_after
    assert broker.publish.await_args.kwargs["headers"]["retry_count"] == "3"
    assert SESSION_ID_HEADER not in broker.publish.await_args.kwargs["headers"]


@pytest.mark.asyncio
async def test_republish_retry_event_carries_session_id(
    kafka_message_factory: Callable[..., dict[str, str]],
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Republished retry events must carry the session ID of the failed attempt."""
    settings = settings_factory()
    fixed_now = 1_000.0
    monkeypatch.setattr("app.kafka.helper.time.time", lambda: fixed_now)
    broker = AsyncMock()
    event = Event.model_validate(kafka_message_factory())

    await _republish_retry_event(
        broker=broker,
        settings=settings,
        event=event,
        original_group_id=None,
        retry_count=0,
        session_id="session-abc",
    )

    broker.publish.assert_awaited_once()
    assert broker.publish.await_args is not None
    assert broker.publish.await_args.kwargs["headers"][SESSION_ID_HEADER] == "session-abc"


@pytest.mark.asyncio
async def test_event_handler_ack_on_permanent_typed_error(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Permanent typed triage errors must be dropped with ACK."""
    labels = {"category": "unknown", "action_type": "unknown", "outcome": "dropped"}
    baseline = _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels)
    settings = settings_factory()
    router, event_handler = build_router(settings=settings, registry=mock_registry(settings))
    mock_agent.run_ticket.side_effect = TriageError("permanent triage", retryable=False)

    event = Event.model_validate(kafka_message_factory())
    with pytest.raises(AckMessage):
        await event_handler(event=event)

    assert (
        _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels) == baseline + 1
    )


@pytest.mark.asyncio
async def test_event_handler_ack_on_invalid_ticket_id(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Non-numeric ticket ids are treated as payload errors and dropped."""
    settings = settings_factory()
    router, event_handler = build_router(settings=settings, registry=mock_registry(settings))

    event = Event.model_validate(kafka_message_factory(ticket="bad-ticket-id"))
    with pytest.raises(AckMessage):
        await event_handler(event=event)

    mock_agent.run_ticket.assert_not_called()


@pytest.mark.asyncio
async def test_event_handler_ack_on_non_finite_raw_ticket_id(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Non-finite raw ticket ids should be dropped instead of retried."""
    settings = settings_factory()
    _, event_handler = build_router(settings=settings, registry=mock_registry(settings))

    raw_event: dict[str, object] = {**kafka_message_factory()}
    raw_event["ticket"] = float("inf")

    with pytest.raises(AckMessage):
        await event_handler(event=raw_event)

    mock_agent.run_ticket.assert_not_called()


@pytest.mark.asyncio
async def test_event_handler_category_wrong_retries_below_threshold(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Category wrong errors with low confidence are retried."""
    settings = settings_factory()
    assert settings.triage is not None
    settings.triage.category_wrong_retry_confidence_threshold = 0.7
    router, event_handler = build_router(settings=settings, registry=mock_registry(settings))
    mock_agent.run_ticket.side_effect = TriageCategoryWrongError(
        "category mismatch",
        confidence=0.2,
    )

    event = Event.model_validate(kafka_message_factory())
    with pytest.raises(NackMessage):
        await event_handler(event=event)


@pytest.mark.asyncio
async def test_event_handler_category_wrong_drops_above_threshold(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Category wrong errors with high confidence are dropped."""
    settings = settings_factory()
    assert settings.triage is not None
    settings.triage.category_wrong_retry_confidence_threshold = 0.7
    router, event_handler = build_router(settings=settings, registry=mock_registry(settings))
    mock_agent.run_ticket.side_effect = TriageCategoryWrongError(
        "category mismatch",
        confidence=0.9,
    )

    event = Event.model_validate(kafka_message_factory())
    with pytest.raises(AckMessage):
        await event_handler(event=event)


@pytest.mark.asyncio
async def test_retry_event_handler_waits_for_retry_after_before_processing(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry consumer should delay processing until the retry_after timestamp expires."""
    settings = settings_factory()
    settings.kafka.retry_delay_seconds = 30
    router, _ = build_router(settings=settings, registry=mock_registry(settings))

    fixed_now = 1_000.0
    retry_after_ms = int((fixed_now + 5.0) * 1000)
    sleep_mock = AsyncMock()
    monkeypatch.setattr("app.kafka.helper.time.time", lambda: fixed_now)
    monkeypatch.setattr("app.kafka.helper.asyncio.sleep", sleep_mock)

    async with TestKafkaBroker(router.broker) as test_broker:
        message = kafka_message_factory()
        await test_broker.publish(
            topic=settings.kafka.retry_topic,
            message=message,
            headers={"retry_after": str(retry_after_ms), "retry_count": "1", SESSION_ID_HEADER: "session-123"},
        )

    sleep_mock.assert_awaited_once()
    assert sleep_mock.await_args is not None
    assert sleep_mock.await_args.args[0] == pytest.approx(5.0)
    assert mock_agent.run_ticket.call_count == 1
    assert mock_agent.run_ticket.call_args.kwargs.get("session_id") == "session-123"


@pytest.mark.asyncio
async def test_retry_reuses_session_id_from_first_failed_attempt(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retries must reuse the Langfuse session ID generated by the first failed attempt."""
    settings = settings_factory()
    router, event_handler = build_router(settings=settings, registry=mock_registry(settings))
    retry_handler = next(
        call.handler._original_call
        for subscriber in router.broker.subscribers
        for call in subscriber.calls
        if getattr(call.handler._original_call, "__name__", "") == "retry_event_handler"
    )

    mock_agent.run_ticket.side_effect = TriageError("retryable triage", retryable=True)
    publish_mock = AsyncMock()
    monkeypatch.setattr(router.broker, "publish", publish_mock)

    event = Event.model_validate(kafka_message_factory())
    with pytest.raises(AckMessage):
        await event_handler(event=event)

    publish_mock.assert_awaited_once()
    assert publish_mock.await_args is not None
    first_session_id = publish_mock.await_args.kwargs["headers"][SESSION_ID_HEADER]
    assert UUID(first_session_id).version == 4

    mock_agent.run_ticket.side_effect = None
    mock_agent.run_ticket.reset_mock()
    with pytest.raises(AckMessage):
        await retry_handler(
            event=event,
            retry_after=None,
            original_group_id=None,
            retry_count="1",
            session_id_header=first_session_id,
        )

    mock_agent.run_ticket.assert_awaited_once()
    assert mock_agent.run_ticket.call_args.kwargs.get("session_id") == first_session_id


@pytest.mark.asyncio
async def test_event_handler_executes_action_when_triage_returns_action(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_action_service: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Verify that when triage returns a result, the action service is invoked."""
    settings = settings_factory()
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    async with TestKafkaBroker(router.broker) as test_broker:
        message = kafka_message_factory()
        await test_broker.publish(topic=settings.kafka.topic, message=message)
        mock_action_service.execute_action.assert_called_once()


def test_router_uses_configured_max_poll_interval(
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Kafka subscribers should inherit the configured poll interval budget."""
    settings = settings_factory()
    settings.kafka.max_poll_interval_ms = 900_000

    router, _ = build_router(settings=settings, registry=mock_registry(settings))

    connection_args_by_topic = {
        tuple(getattr(topic, "name", topic) for topic in typed_subscriber._topics): typed_subscriber._connection_args
        for subscriber in router.broker.subscribers
        for typed_subscriber in (cast(_KafkaSubscriberInspection, subscriber),)
    }
    assert connection_args_by_topic[(settings.kafka.topic,)]["max_poll_interval_ms"] == 900_000
    assert connection_args_by_topic[(settings.kafka.retry_topic,)]["max_poll_interval_ms"] == 900_000


@pytest.mark.asyncio
async def test_retry_event_handler_drops_retry_with_unknown_usecase_header(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    caplog,
) -> None:
    """Retries naming a removed usecase must be dropped instead of being processed by another runtime."""
    settings = settings_factory()
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    labels = {"category": "unknown", "action_type": "unknown", "outcome": "dropped_unknown_usecase"}
    baseline = _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels)
    usecase_baseline = _get_counter_value(
        USECASE_TICKET_OUTCOMES_TOTAL,
        "zammad_ai_usecase_ticket_outcomes_total",
        {**labels, "usecase": "removed-usecase"},
    )

    async with TestKafkaBroker(router.broker) as test_broker:
        with caplog.at_level("ERROR"):
            await test_broker.publish(
                topic=settings.kafka.retry_topic,
                message=kafka_message_factory(),
                headers={"retry_count": "1", "usecase": "removed-usecase"},
            )

    mock_agent.run_ticket.assert_not_called()
    assert "no longer configured" in caplog.text
    assert (
        _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels) == baseline + 1
    )
    assert (
        _get_counter_value(
            USECASE_TICKET_OUTCOMES_TOTAL,
            "zammad_ai_usecase_ticket_outcomes_total",
            {**labels, "usecase": "removed-usecase"},
        )
        == usecase_baseline + 1
    )


@pytest.mark.asyncio
async def test_retry_event_handler_drops_retry_with_unresolvable_payload(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    caplog,
) -> None:
    """Retries without a usecase header whose payload cannot be resolved are dropped and counted."""
    settings = settings_factory()
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    labels = {"category": "unknown", "action_type": "unknown", "outcome": "dropped_unknown_usecase"}
    baseline = _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels)

    async with TestKafkaBroker(router.broker) as test_broker:
        with caplog.at_level("ERROR"):
            await test_broker.publish(
                topic=settings.kafka.retry_topic,
                message={"action": "created", "status": "new", "statusId": "1"},
                headers={"retry_count": "1"},
            )

    mock_agent.run_ticket.assert_not_called()
    assert "unresolved payload" in caplog.text
    assert (
        _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", labels) == baseline + 1
    )


@pytest.mark.asyncio
async def test_retry_event_handler_records_single_outcome_for_unmatched_payload_with_error_policy(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
    caplog,
) -> None:
    """A headerless retry whose payload matches no usecase must be counted exactly once."""
    settings = settings_factory(router=RouterSettings(unmatched_policy="error"))
    router, _ = build_router(settings=settings, registry=mock_registry(settings))
    dropped_labels = {"category": "unknown", "action_type": "unknown", "outcome": "dropped_unknown_usecase"}
    skipped_labels = {"category": "unknown", "action_type": "unknown", "outcome": "skipped_unmatched_usecase"}
    dropped_baseline = _get_counter_value(
        KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", dropped_labels
    )
    skipped_baseline = _get_counter_value(
        KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", skipped_labels
    )

    async with TestKafkaBroker(router.broker) as test_broker:
        with caplog.at_level("ERROR"):
            await test_broker.publish(
                topic=settings.kafka.retry_topic,
                message=kafka_message_factory(anliegenart="Unbekanntes Anliegen"),
                headers={"retry_count": "1"},
            )

    mock_agent.run_ticket.assert_not_called()
    assert "unresolved payload" in caplog.text
    assert (
        _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", dropped_labels)
        == dropped_baseline + 1
    )
    assert (
        _get_counter_value(KAFKA_TICKET_OUTCOMES_TOTAL, "zammad_ai_kafka_ticket_outcomes_total", skipped_labels)
        == skipped_baseline
    )


@pytest.mark.asyncio
async def test_retry_event_handler_resolves_missing_usecase_header_from_payload(
    kafka_message_factory: Callable[..., dict[str, str]],
    mock_agent: MagicMock,
    mock_registry: Callable[[ZammadAISettings], UseCaseRegistry],
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Retries without a usecase header keep resolving their runtime from the payload."""
    settings = settings_factory()
    router, _ = build_router(settings=settings, registry=mock_registry(settings))

    async with TestKafkaBroker(router.broker) as test_broker:
        await test_broker.publish(
            topic=settings.kafka.retry_topic,
            message=kafka_message_factory(),
            headers={"retry_count": "1"},
        )

    mock_agent.run_ticket.assert_called_once()
