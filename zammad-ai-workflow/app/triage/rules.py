"""Action-rule evaluation for triage routing.

This module holds the deterministic mapping from a resolved category to a
follow-up action, extracted from `TriageService.get_action_name` so the triage
service and the agentic route tool (`app.agent.tools`) evaluate the same rules.

Condition values that depend on the ticket message are extracted lazily through
the provided handler and cached per evaluation, so each extraction sub-call runs
at most once per routing decision.
"""

from datetime import datetime
from typing import Protocol

from app.models.triage import CategorizationResult, DaysSinceRequestResponse, ProcessingIdResponse
from app.settings.triage import ActionRule
from app.utils.logging import getLogger

from .helper import get_operator_function

logger = getLogger("zammad-ai.triage.rules")


class ExtractionHandler(Protocol):
    """Extraction sub-calls required to evaluate message-dependent conditions."""

    async def extract_days_since_request(
        self, *, message: str, today: str, session_id: str | None = None
    ) -> DaysSinceRequestResponse:
        """Extract the number of days since the request was made."""
        ...

    async def extract_processing_id(self, *, message: str, session_id: str | None = None) -> ProcessingIdResponse:
        """Extract a processing identifier from the message."""
        ...


async def resolve_action_name(
    *,
    handler: ExtractionHandler,
    categorization_result: CategorizationResult,
    message: str,
    action_rules: list[ActionRule],
    no_category_name: str,
    no_action_name: str,
    session_id: str | None = None,
) -> str:
    """Select the action name for a categorization using the configured action rules.

    Evaluates the action rules associated with the categorization's category. If a
    rule defines ordered conditions, each condition is evaluated (possibly extracting
    values from the provided message via the handler) and its action_name is returned
    when the condition matches. If a rule matches but none of its conditions match,
    the rule's default action_name is returned. If the categorization has no category,
    the no-category fallback, or no rule matches, the fallback action name is returned.

    Parameters:
        handler (ExtractionHandler): Extraction sub-calls used to resolve condition
            values such as `days_since_request` or `processing_id`.
        categorization_result (CategorizationResult): The categorization outcome whose
            category guides rule selection.
        message (str): Text used to extract condition values.
        action_rules (list[ActionRule]): Configured action rules.
        no_category_name (str): Name of the fallback category; a missing or fallback
            category always resolves to the fallback action.
        no_action_name (str): Fallback action name returned when no rule matches.
        session_id (str | None): Optional session identifier forwarded to extraction calls.

    Returns:
        str: The chosen action name, or the fallback action name when no rule or
        matching condition is found.

    Raises:
        Exception: Errors from the extraction sub-calls (for example `GenAIError`)
            propagate unchanged; callers wrap them into their orchestration error
            type (see `TriageService.get_action_name`).
    """
    days_since_request = None
    days_since_request_extracted = False
    processing_id = None
    processing_id_extracted = False

    # If no category or it's the no_category, always return no_action
    if not categorization_result.category or categorization_result.category.name == no_category_name:
        return no_action_name

    # Find matching action rule
    for rule in action_rules:
        if rule.category_name == categorization_result.category.name:
            # If there are conditions, evaluate them
            if rule.conditions:
                conditions = sorted(rule.conditions, key=lambda condition: condition.priority)
                for condition in conditions:
                    if condition.field == "days_since_request":
                        if not days_since_request_extracted:
                            days_result: DaysSinceRequestResponse = await handler.extract_days_since_request(
                                message=message,
                                today=datetime.now().date().isoformat(),
                                session_id=session_id,
                            )
                            days_since_request = days_result.days_since_request
                            days_since_request_extracted = True
                        if days_since_request is None:
                            continue
                        if (get_operator_function(operator=condition.operator))(days_since_request, condition.value):
                            return condition.action_name

                    if condition.field == "processing_id":
                        if not processing_id_extracted:
                            processing_result: ProcessingIdResponse = await handler.extract_processing_id(
                                message=message,
                                session_id=session_id,
                            )
                            processing_id = processing_result.processing_id
                            processing_id_extracted = True
                        if get_operator_function(operator=condition.operator)(processing_id, condition.value):
                            return condition.action_name
            return rule.action_name

    # Default action if no rules matched
    return no_action_name
