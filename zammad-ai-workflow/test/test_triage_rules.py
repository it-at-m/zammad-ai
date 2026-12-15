"""Tests for the shared action-rule evaluation used by triage and the agent route tool."""

import pytest

from app.errors import GenAIError
from app.models.triage import CategorizationResult, DaysSinceRequestResponse, ProcessingIdResponse
from app.settings.triage import ActionRule, Category, Condition, ConditionOperator
from app.triage.rules import resolve_action_name


class FakeExtractionHandler:
    """Test double recording extraction calls and returning configured values."""

    def __init__(self, days_since_request: int | None = None, processing_id: str = "") -> None:
        """Initialize the fake handler with configured extraction results."""
        self.days_since_request = days_since_request
        self.processing_id = processing_id
        self.days_calls = 0
        self.processing_id_calls = 0

    async def extract_days_since_request(
        self, *, message: str, today: str, session_id: str | None = None
    ) -> DaysSinceRequestResponse:
        """Return the configured days-since-request value and record the call."""
        del message, today, session_id
        self.days_calls += 1
        return DaysSinceRequestResponse(days_since_request=self.days_since_request, reason="test")

    async def extract_processing_id(self, *, message: str, session_id: str | None = None) -> ProcessingIdResponse:
        """Return the configured processing id and record the call."""
        del message, session_id
        self.processing_id_calls += 1
        return ProcessingIdResponse(processing_id=self.processing_id)


def _categorization(category_name: str | None) -> CategorizationResult:
    """Build a categorization result for the given category name."""
    return CategorizationResult(
        category=Category(name=category_name) if category_name else None,
        reasoning="test reasoning",
        confidence=0.9,
    )


def _rule(category_name: str, action_name: str, conditions: list[Condition] | None = None) -> ActionRule:
    """Build an action rule for the given category."""
    return ActionRule(category_name=category_name, action_name=action_name, conditions=conditions)


def _days_condition(priority: int, operator: ConditionOperator, value: int, action_name: str) -> Condition:
    """Build a days_since_request condition."""
    return Condition(
        priority=priority, field="days_since_request", operator=operator, value=value, action_name=action_name
    )


def _processing_id_condition(priority: int, operator: ConditionOperator, value: str, action_name: str) -> Condition:
    """Build a processing_id condition."""
    return Condition(priority=priority, field="processing_id", operator=operator, value=value, action_name=action_name)


async def test_no_category_returns_no_action_without_extraction() -> None:
    """A missing category resolves to the fallback action without any extraction calls."""
    handler = FakeExtractionHandler()

    action_name = await resolve_action_name(
        handler=handler,
        categorization_result=_categorization(None),
        message="message",
        action_rules=[_rule("Fragen", "ai_response")],
        no_category_name="Cannot Categorize",
        no_action_name="no_action",
    )

    assert action_name == "no_action"
    assert handler.days_calls == 0
    assert handler.processing_id_calls == 0


async def test_no_category_name_returns_no_action() -> None:
    """The configured fallback category resolves to the fallback action."""
    handler = FakeExtractionHandler(days_since_request=5)

    action_name = await resolve_action_name(
        handler=handler,
        categorization_result=_categorization("Cannot Categorize"),
        message="message",
        action_rules=[_rule("Cannot Categorize", "ai_response")],
        no_category_name="Cannot Categorize",
        no_action_name="no_action",
    )

    assert action_name == "no_action"
    assert handler.days_calls == 0


async def test_rule_without_conditions_returns_rule_action() -> None:
    """A matching rule without conditions resolves to the rule's action."""
    handler = FakeExtractionHandler()

    action_name = await resolve_action_name(
        handler=handler,
        categorization_result=_categorization("Fragen"),
        message="message",
        action_rules=[_rule("Fragen", "ai_response")],
        no_category_name="Cannot Categorize",
        no_action_name="no_action",
    )

    assert action_name == "ai_response"


async def test_condition_match_returns_condition_action() -> None:
    """A matching days_since_request condition overrides the rule's default action."""
    handler = FakeExtractionHandler(days_since_request=45)

    action_name = await resolve_action_name(
        handler=handler,
        categorization_result=_categorization("Status Inquiries"),
        message="message",
        action_rules=[
            _rule(
                "Status Inquiries",
                "no_action",
                conditions=[_days_condition(1, "greater_equals", 30, "no_action")],
            )
        ],
        no_category_name="Cannot Categorize",
        no_action_name="no_action",
    )

    assert action_name == "no_action"
    assert handler.days_calls == 1


async def test_days_extraction_cached_across_conditions() -> None:
    """The days_since_request extraction runs at most once per evaluation."""
    handler = FakeExtractionHandler(days_since_request=45)

    action_name = await resolve_action_name(
        handler=handler,
        categorization_result=_categorization("Status Inquiries"),
        message="message",
        action_rules=[
            _rule(
                "Status Inquiries",
                "no_action",
                conditions=[
                    _days_condition(1, "less", 10, "ai_response"),
                    _days_condition(2, "greater_equals", 30, "no_action"),
                ],
            )
        ],
        no_category_name="Cannot Categorize",
        no_action_name="no_action",
    )

    assert action_name == "no_action"
    assert handler.days_calls == 1


async def test_days_unknown_skips_condition_and_falls_back() -> None:
    """An unknown days_since_request value skips the condition and uses the rule default."""
    handler = FakeExtractionHandler(days_since_request=None)

    action_name = await resolve_action_name(
        handler=handler,
        categorization_result=_categorization("Status Inquiries"),
        message="message",
        action_rules=[
            _rule(
                "Status Inquiries",
                "no_action",
                conditions=[
                    _days_condition(1, "less", 10, "ai_response"),
                    _days_condition(2, "greater_equals", 30, "no_action"),
                ],
            )
        ],
        no_category_name="Cannot Categorize",
        no_action_name="no_action",
    )

    assert action_name == "no_action"
    assert handler.days_calls == 1


async def test_processing_id_condition_match() -> None:
    """A matching processing_id condition overrides the rule's default action."""
    handler = FakeExtractionHandler(processing_id="KVRII/44111")

    action_name = await resolve_action_name(
        handler=handler,
        categorization_result=_categorization("Fragen"),
        message="message",
        action_rules=[
            _rule(
                "Fragen",
                "no_action",
                conditions=[_processing_id_condition(1, "not_equals", "", "ai_response")],
            )
        ],
        no_category_name="Cannot Categorize",
        no_action_name="no_action",
    )

    assert action_name == "ai_response"
    assert handler.processing_id_calls == 1


async def test_condition_not_met_falls_through_to_rule_default() -> None:
    """When no condition matches, the rule's default action is used."""
    handler = FakeExtractionHandler(days_since_request=5)

    action_name = await resolve_action_name(
        handler=handler,
        categorization_result=_categorization("Status Inquiries"),
        message="message",
        action_rules=[
            _rule(
                "Status Inquiries",
                "no_action",
                conditions=[_days_condition(1, "greater_equals", 30, "no_action")],
            )
        ],
        no_category_name="Cannot Categorize",
        no_action_name="no_action",
    )

    assert action_name == "no_action"


async def test_condition_priority_ordering() -> None:
    """Conditions are evaluated in priority order, not definition order."""
    handler = FakeExtractionHandler(days_since_request=45)

    action_name = await resolve_action_name(
        handler=handler,
        categorization_result=_categorization("Status Inquiries"),
        message="message",
        action_rules=[
            _rule(
                "Status Inquiries",
                "no_action",
                conditions=[
                    _days_condition(2, "greater", 100, "escalation"),
                    _days_condition(1, "greater_equals", 30, "no_action"),
                ],
            )
        ],
        no_category_name="Cannot Categorize",
        no_action_name="no_action",
    )

    assert action_name == "no_action"


async def test_no_matching_rule_returns_no_action() -> None:
    """Without a rule for the category, the fallback action is returned."""
    handler = FakeExtractionHandler()

    action_name = await resolve_action_name(
        handler=handler,
        categorization_result=_categorization("Fragen"),
        message="message",
        action_rules=[_rule("Other Category", "ai_response")],
        no_category_name="Cannot Categorize",
        no_action_name="no_action",
    )

    assert action_name == "no_action"


async def test_extraction_errors_propagate_unwrapped() -> None:
    """Extraction failures propagate unchanged; error wrapping is the caller's job."""

    class FailingHandler(FakeExtractionHandler):
        """Handler whose days-since-request extraction always fails."""

        async def extract_days_since_request(
            self, *, message: str, today: str, session_id: str | None = None
        ) -> DaysSinceRequestResponse:
            """Raise a retryable GenAI error."""
            del message, today, session_id
            raise GenAIError("extraction failed", retryable=True)

    handler = FailingHandler()

    with pytest.raises(GenAIError):
        await resolve_action_name(
            handler=handler,
            categorization_result=_categorization("Status Inquiries"),
            message="message",
            action_rules=[
                _rule(
                    "Status Inquiries",
                    "no_action",
                    conditions=[_days_condition(1, "greater_equals", 30, "no_action")],
                )
            ],
            no_category_name="Cannot Categorize",
            no_action_name="no_action",
        )
