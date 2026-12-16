"""Kafka router setup for Zammad AI ticket events."""

from collections.abc import Callable
from logging import Logger

from faststream import AckPolicy
from faststream.exceptions import AckMessage
from faststream.kafka.fastapi import Context, KafkaRouter
from faststream.kafka.prometheus import KafkaPrometheusMiddleware
from faststream.security import BaseSecurity
from prometheus_client import REGISTRY
from pydantic import ValidationError

from app.action.service import ActionService
from app.agent.service import AgentService, PipelineResult
from app.errors import KafkaPayloadError, UnmatchedUsecaseError
from app.kafka.helper import (
    USECASE_HEADER,
    _handle_processing_exception,
    _parse_original_group_id,
    _parse_retry_count,
    _parse_session_id,
    _parse_usecase,
    _reschedule_retry_event,
    _restore_ticket_group,
    _safe_ticket_id,
    _sleep_until_retry_after,
)
from app.metrics import record_kafka_ticket_outcome, record_processed_main_kafka_event
from app.models.kafka import Event
from app.models.triage import TriageResult
from app.models.zammad import ZammadTicket
from app.observe.langfuse import generate_session_id
from app.settings import ZammadAISettings
from app.usecases.registry import UseCaseRegistry
from app.usecases.resolver import UseCaseResolver
from app.utils.logging import getLogger, usecase_logging
from app.utils.status import track_activity
from app.zammad.base import BaseZammadClient, TicketNotFoundError, ZammadConnectionError, ZammadRetryableError
from app.zammad.processing import ensure_ticket_not_already_processed

from .security import setup_security

logger: Logger = getLogger(name="zammad-ai.kafka.broker")


async def _process_ticket_event(
    *,
    settings: ZammadAISettings,
    agent_service: AgentService,
    action_service: ActionService,
    event: Event | dict[str, object],
    group_state: dict[str, int | str | None],
    record_processed_event: bool = False,
    allow_in_ai_group: bool = False,
    session_id: str | None = None,
    allow_no_answer_internal_note: bool = False,
) -> None:
    """Parse and process a Kafka event.

    Parameters:
        settings (ZammadAISettings): Active usecase runtime settings for the event.
        agent_service (AgentService): Agentic pipeline facade used to triage the ticket and generate the answer.
        action_service (ActionService): Action service used to execute the triage result.
        event (Event | dict[str, object]): Raw Kafka event payload.
        group_state (dict[str, int | str | None]): Mutable state shared with the caller across processing steps.
        record_processed_event (bool): Whether to increment the main-topic ingress metric.
        allow_in_ai_group (bool): Whether tickets already located in the AI group may be processed.
        session_id (str | None): Langfuse session ID to reuse from a previous failed attempt; if None a new one is generated. Retries pass the original ID so all attempts share one Langfuse session.
        allow_no_answer_internal_note (bool): Whether a retry may proceed despite an existing no-answer internal note and add another one.
    """
    if not session_id:
        session_id = generate_session_id()
    group_state["session_id"] = session_id
    if isinstance(event, Event):
        raw_request_type = event.request_type
        raw_action = event.action
        raw_ticket_id = _safe_ticket_id(event.ticket)
    else:
        raw_request_type = event.get("anliegenart") or event.get("requestType") or event.get("request_type")
        raw_action = event.get("action")
        raw_ticket_id = _safe_ticket_id(event.get("ticket"))
    logger.debug(
        "Received Kafka event",
        extra={
            "handler_stage": "event_received",
            "request_type": None if raw_request_type is None else str(raw_request_type),
            "action": None if raw_action is None else str(raw_action),
            "ticket_id": raw_ticket_id,
        },
    )

    try:
        parsed_event: Event = Event.model_validate(event)
    except ValidationError as e:
        logger.error(
            "Failed to parse Kafka event payload",
            extra={"handler_stage": "payload_validation_failed"},
            exc_info=True,
        )
        raise AckMessage() from e

    try:
        ticket_id = int(parsed_event.ticket)
    except TypeError, ValueError:
        raise KafkaPayloadError("Invalid ticket id in Kafka payload")

    if record_processed_event:
        record_processed_main_kafka_event()

    zammad_client: BaseZammadClient = agent_service.zammad_client
    try:
        ticket: ZammadTicket = await zammad_client.get_ticket(id=ticket_id)
    except TicketNotFoundError as e:
        logger.warning(
            "Ticket no longer exists in Zammad",
            extra={"handler_stage": "ticket_lookup", "ticket_id": ticket_id},
            exc_info=True,
        )
        raise KafkaPayloadError("Ticket was not found", retryable=False) from e
    except (ZammadRetryableError, ZammadConnectionError) as e:
        logger.error(
            "Error connecting to Zammad",
            extra={"handler_stage": "ticket_lookup", "ticket_id": ticket_id},
            exc_info=True,
        )
        raise KafkaPayloadError("Failed due to Zammad connection error", retryable=True) from e

    original_group_id: int | None = ticket.group_id
    original_group_name: str | None = ticket.group_name

    ensure_ticket_not_already_processed(
        ticket,
        ai_group_id=settings.zammad.ai_ticket_group_id,
        ai_group_name=settings.zammad.ai_ticket_group_name,
        ai_ticket_author=settings.zammad.ai_ticket_author,
        duplicate_detection_enabled=settings.zammad.duplicate_detection_enabled,
        allow_in_ai_group=allow_in_ai_group,
        allow_no_answer_internal_note=allow_no_answer_internal_note,
    )

    if (
        settings.zammad.type == "eai"
        and settings.zammad.ai_ticket_group_id is not None
        and original_group_id is not None
        and original_group_id != settings.zammad.ai_ticket_group_id
    ):
        try:
            await zammad_client.update_ticket_group(ticket_id=ticket_id, group_id=settings.zammad.ai_ticket_group_id)
            group_state["original_group_id"] = original_group_id
            logger.info(
                "Moved ticket to AI group",
                extra={
                    "handler_stage": "move_to_ai_group",
                    "ticket_id": ticket_id,
                    "target_group_id": settings.zammad.ai_ticket_group_id,
                },
            )
        except (ZammadRetryableError, ZammadConnectionError) as e:
            logger.error(
                "Error connecting to Zammad while moving ticket to AI group",
                extra={
                    "handler_stage": "move_to_ai_group",
                    "ticket_id": ticket_id,
                    "target_group_id": settings.zammad.ai_ticket_group_id,
                },
                exc_info=True,
            )
            raise KafkaPayloadError(
                "Failed due to Zammad connection error while moving ticket to AI group",
                retryable=True,
            ) from e
    else:
        original_group_id = None

    pipeline: PipelineResult = await agent_service.run_ticket(ticket=ticket, session_id=session_id)
    result: TriageResult = pipeline.triage
    group_state["category"] = result.category.name
    group_state["action_type"] = result.action.type.value
    logger.debug(
        "Triage result ready",
        extra={
            "handler_stage": "triage_complete",
            "ticket_id": ticket_id,
            "category": result.category.name,
            "action": result.action.name,
            "confidence": result.confidence,
        },
    )
    await action_service.execute_action(
        ticket_id=ticket_id,
        triage=result,
        answer_result=pipeline.answer,
        original_group_id=original_group_id,
        original_group_name=original_group_name,
        allow_in_ai_group=allow_in_ai_group,
        allow_no_answer_internal_note=allow_no_answer_internal_note,
    )


def _get_group_state_str(group_state: dict[str, int | str | None], key: str) -> str | None:
    """Return a string value from group state when present."""
    value = group_state.get(key)
    return value if isinstance(value, str) else None


def _get_group_state_int(group_state: dict[str, int | str | None], key: str) -> int | None:
    """Return an integer value from group state when present."""
    value = group_state.get(key)
    return value if isinstance(value, int) else None


def build_router(settings: ZammadAISettings, registry: UseCaseRegistry | None = None) -> tuple[KafkaRouter, Callable]:
    """Create and configure a KafkaRouter and its subscriber event handler for ticket triage.

    Parameters:
        settings (ZammadAISettings): Application settings with at least one configured usecase.
        registry (UseCaseRegistry | None): Pre-built usecase registry to reuse instead of building a new one.

    Returns:
        tuple[KafkaRouter, Callable]: The configured KafkaRouter and its subscriber event handler.
    """
    logger.info("Building Kafka router")

    # Security setup
    security: BaseSecurity = setup_security(kafka_settings=settings.kafka)

    # Kafka Router
    router = KafkaRouter(
        bootstrap_servers=settings.kafka.broker_url,
        client_id=settings.kafka.client_id,
        logger=logger,
        log_level=settings.kafka.log_level,
        security=security,
        middlewares=(
            KafkaPrometheusMiddleware(
                registry=REGISTRY,
                app_name="zammad-ai",
                metrics_prefix="zammad_ai_kafka",
            ),
        ),
    )
    if registry is None:
        registry = UseCaseRegistry(settings)
    resolver = UseCaseResolver(settings.usecases)

    def runtime_for_event(
        event: Event | dict[str, object],
    ) -> tuple[ZammadAISettings, AgentService, ActionService, str]:
        try:
            parsed = Event.model_validate(event)
        except ValidationError as e:
            raise KafkaPayloadError("Kafka event payload could not be resolved to a usecase") from e
        definition = resolver.resolve_event(parsed)
        if definition is None:
            match settings.router.unmatched_policy:
                case "skip":
                    logger.info(
                        "Skipping Kafka event that matched no configured usecase.",
                        extra={
                            "request_type": parsed.request_type,
                            "action": parsed.action,
                            "ticket_id": _safe_ticket_id(parsed.ticket),
                        },
                    )
                    record_kafka_ticket_outcome(
                        category=None,
                        action_type=None,
                        outcome="skipped_unmatched_usecase",
                    )
                    raise AckMessage()
                case "fallback":
                    if settings.router.fallback_usecase is None:
                        raise KafkaPayloadError("No fallback usecase is configured")
                    definition = next(
                        (usecase for usecase in settings.usecases if usecase.name == settings.router.fallback_usecase),
                        None,
                    )
                    if definition is None:
                        raise KafkaPayloadError("Configured fallback usecase is not available")
                case "error":
                    raise UnmatchedUsecaseError("Kafka event did not match a configured usecase")
            if definition is None:
                raise KafkaPayloadError("No usecase could be resolved for Kafka event")
        runtime = registry.runtimes.get(definition.name)
        if runtime is None:
            raise KafkaPayloadError("Resolved Kafka usecase runtime is not available")
        return runtime.settings, runtime.agent_service, runtime.action_service, definition.name

    broker = router.broker

    @router.subscriber(
        settings.kafka.topic,
        group_id=settings.kafka.group_id,
        ack_policy=AckPolicy.NACK_ON_ERROR,
        max_workers=settings.kafka.max_workers,
        max_poll_interval_ms=settings.kafka.max_poll_interval_ms,
    )
    async def event_handler(event: Event | dict[str, object]) -> None:
        """Process a Kafka event from the main topic."""
        async with track_activity():
            group_state: dict[str, int | str | None] = {}
            try:
                active_settings, active_agent, active_action, usecase = runtime_for_event(event)
            except AckMessage:
                raise
            except UnmatchedUsecaseError as e:
                record_kafka_ticket_outcome(
                    category=None,
                    action_type=None,
                    outcome="skipped_unmatched_usecase",
                )
                logger.error("Dropping Kafka event with an unresolvable usecase.", exc_info=True)
                raise AckMessage() from e
            except KafkaPayloadError as e:
                logger.error("Dropping Kafka event with an unresolvable usecase.", exc_info=True)
                raise AckMessage() from e

            with usecase_logging(usecase):
                ticket_id = (
                    _safe_ticket_id(event.ticket) if isinstance(event, Event) else _safe_ticket_id(event.get("ticket"))
                )
                try:
                    logger.debug("Resolved Kafka event usecase")
                    await _process_ticket_event(
                        settings=active_settings,
                        agent_service=active_agent,
                        action_service=active_action,
                        event=event,
                        group_state=group_state,
                        record_processed_event=True,
                    )
                    original_group_id = _get_group_state_int(group_state, "original_group_id")
                    if original_group_id is not None and ticket_id is not None:
                        await _restore_ticket_group(
                            zammad_client=active_agent.zammad_client,
                            ticket_id=ticket_id,
                            group_id=original_group_id,
                            handler_stage="restore_ticket_group",
                            log_message="Moved ticket back to original group",
                            expected_group_id=active_settings.zammad.ai_ticket_group_id,
                            retry_attempts=active_settings.kafka.group_restore_retry_attempts,
                            retry_delay_seconds=active_settings.kafka.group_restore_retry_delay_seconds,
                        )
                except AckMessage:
                    raise
                except Exception as e:
                    if active_settings.triage is None:
                        raise RuntimeError("Active usecase has no triage settings")
                    await _handle_processing_exception(
                        e,
                        ticket_id=ticket_id,
                        category_wrong_retry_confidence_threshold=active_settings.triage.category_wrong_retry_confidence_threshold,
                        broker=broker,
                        settings=active_settings,
                        zammad_client=active_agent.zammad_client,
                        event=Event.model_validate(event) if not isinstance(event, Event) else event,
                        original_group_id=_get_group_state_int(group_state, "original_group_id"),
                        retry_count=0,
                        category=_get_group_state_str(group_state, "category"),
                        action_type=_get_group_state_str(group_state, "action_type"),
                        session_id=_get_group_state_str(group_state, "session_id"),
                    )
                raise AckMessage()

    @router.subscriber(
        settings.kafka.retry_topic,
        group_id=settings.kafka.group_id,
        max_workers=settings.kafka.max_workers,
        ack_policy=AckPolicy.NACK_ON_ERROR,
        max_poll_interval_ms=settings.kafka.max_poll_interval_ms,
    )
    async def retry_event_handler(
        event: Event | dict[str, object],
        retry_after: object | None = Context("message.headers.retry_after"),
        original_group_id: object | None = Context("message.headers.original_group_id"),
        retry_count: object | None = Context("message.headers.retry_count"),
        usecase_header: object | None = Context(f"message.headers.{USECASE_HEADER}"),
        session_id_header: object | None = Context("message.headers.session_id"),
    ) -> None:
        """Process retryable Kafka events after waiting for their retry window."""
        async with track_activity():
            group_state: dict[str, int | str | None] = {}
            usecase_name = _parse_usecase(usecase_header)
            runtime = registry.runtimes.get(usecase_name) if usecase_name is not None else None
            if runtime is None:
                if usecase_name is not None:
                    logger.error(
                        "Dropping Kafka retry that names a usecase which is no longer configured; "
                        "resolving it from its payload could process it against a different "
                        "Zammad instance than the one that produced the retry.",
                        extra={"usecase": usecase_name},
                    )
                    record_kafka_ticket_outcome(
                        category=None,
                        action_type=None,
                        outcome="dropped_unknown_usecase",
                        usecase=usecase_name,
                    )
                    raise AckMessage()
                logger.warning("Kafka retry is missing a usecase header; resolving from its payload.")
                try:
                    active_settings, active_agent, active_action, usecase_name = runtime_for_event(event)
                except KafkaPayloadError as e:
                    logger.error("Dropping Kafka retry with an unresolved payload.", exc_info=True)
                    record_kafka_ticket_outcome(
                        category=None,
                        action_type=None,
                        outcome="dropped_unknown_usecase",
                    )
                    raise AckMessage() from e
            else:
                active_settings, active_agent, active_action = (
                    runtime.settings,
                    runtime.agent_service,
                    runtime.action_service,
                )
            with usecase_logging(usecase_name):
                parsed_retry_count = _parse_retry_count(retry_count)
                parsed_original_group_id = _parse_original_group_id(original_group_id)
                parsed_session_id = _parse_session_id(session_id_header)
                remaining_delay_seconds = await _sleep_until_retry_after(
                    retry_after,
                    retry_delay_seconds=active_settings.kafka.retry_delay_seconds,
                )
                if remaining_delay_seconds is not None:
                    await _reschedule_retry_event(
                        broker=broker,
                        settings=active_settings,
                        event=event,
                        original_group_id=parsed_original_group_id,
                        retry_count=parsed_retry_count,
                        remaining_delay_seconds=remaining_delay_seconds,
                        session_id=parsed_session_id,
                    )
                    raise AckMessage()
                ticket_id = (
                    _safe_ticket_id(event.ticket) if isinstance(event, Event) else _safe_ticket_id(event.get("ticket"))
                )
                try:
                    await _process_ticket_event(
                        settings=active_settings,
                        agent_service=active_agent,
                        action_service=active_action,
                        event=event,
                        group_state=group_state,
                        record_processed_event=False,
                        allow_in_ai_group=True,
                        allow_no_answer_internal_note=True,
                        session_id=parsed_session_id,
                    )
                    if parsed_original_group_id is None:
                        parsed_original_group_id = _get_group_state_int(group_state, "original_group_id")
                    if parsed_original_group_id is not None and ticket_id is not None:
                        await _restore_ticket_group(
                            zammad_client=active_agent.zammad_client,
                            ticket_id=ticket_id,
                            group_id=parsed_original_group_id,
                            handler_stage="restore_ticket_group",
                            log_message="Moved ticket back to original group",
                            expected_group_id=active_settings.zammad.ai_ticket_group_id,
                            retry_attempts=active_settings.kafka.group_restore_retry_attempts,
                            retry_delay_seconds=active_settings.kafka.group_restore_retry_delay_seconds,
                        )
                except AckMessage:
                    raise
                except Exception as e:
                    parsed_original_group_id = _parse_original_group_id(original_group_id)
                    if parsed_original_group_id is None:
                        parsed_original_group_id = _get_group_state_int(group_state, "original_group_id")
                    assert active_settings.triage is not None
                    await _handle_processing_exception(
                        e,
                        ticket_id=ticket_id,
                        category_wrong_retry_confidence_threshold=active_settings.triage.category_wrong_retry_confidence_threshold,
                        broker=broker,
                        settings=active_settings,
                        zammad_client=active_agent.zammad_client,
                        event=Event.model_validate(event) if not isinstance(event, Event) else event,
                        original_group_id=parsed_original_group_id,
                        retry_count=parsed_retry_count,
                        category=_get_group_state_str(group_state, "category"),
                        action_type=_get_group_state_str(group_state, "action_type"),
                        session_id=_get_group_state_str(group_state, "session_id") or parsed_session_id,
                    )
                raise AckMessage()

    return router, event_handler
