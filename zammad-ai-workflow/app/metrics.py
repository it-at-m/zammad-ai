"""Prometheus business metrics shared across Kafka processing flows."""

from prometheus_client import Counter, Gauge, Histogram

from app.settings.triage import ActionTypes

KAFKA_EVENTS_TOTAL = Counter(
    name="zammad_ai_kafka_events_total",
    documentation="Total main-topic Kafka events that passed filtering and entered processing.",
)

# Triage run metrics: definitions stay registered for dashboard continuity; the
# emission moves to the agentic pipeline (see docs/agent-loop-migration.md).
TRIAGE_RUN_DURATION_SECONDS = Histogram(
    name="zammad_ai_triage_run_duration_seconds",
    documentation="Duration of triage runs in seconds.",
    labelnames=("outcome",),
)

TRIAGE_RUNS_IN_PROGRESS = Gauge(
    name="zammad_ai_triage_runs_in_progress",
    documentation="Number of triage runs currently in progress.",
)

# Answer run metrics: definitions stay registered for dashboard continuity; the
# emission moves to the agentic pipeline (see docs/agent-loop-migration.md).
ANSWER_RUN_DURATION_SECONDS = Histogram(
    name="zammad_ai_answer_run_duration_seconds",
    documentation="Duration of answer runs in seconds.",
    labelnames=("outcome",),
)

ANSWER_RUNS_IN_PROGRESS = Gauge(
    name="zammad_ai_answer_runs_in_progress",
    documentation="Number of answer runs currently in progress.",
)

KAFKA_TICKET_OUTCOMES_TOTAL = Counter(
    name="zammad_ai_kafka_ticket_outcomes_total",
    documentation="Total Kafka-driven ticket outcomes by triage category, action type, and outcome.",
    labelnames=("category", "action_type", "outcome"),
)

POLLING_CYCLES_TOTAL = Counter(
    name="zammad_ai_polling_cycles_total",
    documentation="Total polling cycles by outcome.",
    labelnames=("outcome",),
)

POLLING_TICKET_OUTCOMES_TOTAL = Counter(
    name="zammad_ai_polling_ticket_outcomes_total",
    documentation="Total polling-driven ticket outcomes by triage category, action type, and outcome.",
    labelnames=("category", "action_type", "outcome"),
)

USECASE_TICKET_OUTCOMES_TOTAL = Counter(
    name="zammad_ai_usecase_ticket_outcomes_total",
    documentation="Ticket outcomes with the resolved usecase dimension.",
    labelnames=("usecase", "category", "action_type", "outcome"),
)


def record_processed_main_kafka_event() -> None:
    """Count a main-topic Kafka event once it passes filtering and enters processing."""
    KAFKA_EVENTS_TOTAL.inc()


def record_kafka_ticket_outcome(
    *, category: str | None, action_type: ActionTypes | str | None, outcome: str, usecase: str | None = None
) -> None:
    """Count a Kafka-driven ticket outcome with normalized labels."""
    KAFKA_TICKET_OUTCOMES_TOTAL.labels(
        category=(category or "unknown").strip() or "unknown",
        action_type=_normalize_action_type(action_type),
        outcome=outcome,
    ).inc()
    if usecase:
        USECASE_TICKET_OUTCOMES_TOTAL.labels(
            usecase=usecase,
            category=(category or "unknown").strip() or "unknown",
            action_type=_normalize_action_type(action_type),
            outcome=outcome,
        ).inc()


def _normalize_action_type(action_type: ActionTypes | str | None) -> str:
    """Normalize configured action types to stable Prometheus label values."""
    if action_type == ActionTypes.AIAnswer or action_type == "AIAnswer":
        return "ai_answer"
    if action_type == ActionTypes.StaticAnswer or action_type == "StaticAnswer":
        return "static_answer"
    if action_type == ActionTypes.NoAction or action_type == "NoAction":
        return "no_action"
    if isinstance(action_type, str) and action_type.strip():
        return action_type.strip().lower()
    return "unknown"


def record_polling_cycle(*, outcome: str) -> None:
    """Count a polling cycle with its outcome."""
    POLLING_CYCLES_TOTAL.labels(outcome=outcome).inc()


def record_polling_ticket_outcome(
    *, category: str | None, action_type: ActionTypes | str | None, outcome: str, usecase: str | None = None
) -> None:
    """Count a polling-driven ticket outcome with normalized labels."""
    POLLING_TICKET_OUTCOMES_TOTAL.labels(
        category=(category or "unknown").strip() or "unknown",
        action_type=_normalize_action_type(action_type),
        outcome=outcome,
    ).inc()
    if usecase:
        USECASE_TICKET_OUTCOMES_TOTAL.labels(
            usecase=usecase,
            category=(category or "unknown").strip() or "unknown",
            action_type=_normalize_action_type(action_type),
            outcome=outcome,
        ).inc()
