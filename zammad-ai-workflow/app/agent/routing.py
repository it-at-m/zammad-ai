"""Route tool for the agentic loop: categorize sub-call plus action resolution.

`route_request` encapsulates the legacy triage classification as one tool the
loop model calls before submitting: a categorize sub-call through the
`RoutingPromptAssembler` prompt seam, followed by action resolution through the
`ActionRuleResolver` seam. The tool writes the resolved category and action into
the shared `AgentContext`, which unlocks the submit gate and feeds the
deterministic loop exit.

The behavior mirrors `TriageService.predict_category` and `get_action_name`
behavior-neutrally:

- An empty prepared message resolves to the configured no-category and no-action
  without any GenAI call.
- An invalid predicted category consumes one attempt and retries within the same
  tool call; exhausting `max_categorize_attempts` (shared across all
  `route_request` calls of a run) raises `TriageCategoryWrongError` with the
  last model confidence, so the broker classification via `classify_exception`
  keeps working unchanged.
- A `GenAIError` from the categorize or extraction sub-calls raises a retryable
  `TriageError` immediately and does not consume an attempt.
- A predicted no-category resolves to the no-action without consulting the
  action rules, exactly like the legacy `get_action_name`; an unknown action
  name falls back to the no-action.

Guardrails, preparser, attachment resolution, and length truncation stay outside
the tool: the facade prepares `AgentContext.user_text` before the loop starts,
and guardrails move to a dedicated graph entry node.

The two seams are the frozen coupling points from the migration plan: Dev B
swaps the assembler implementation to the block-based prompts and provides the
extracted action-rule evaluator, without this tool changing.
"""

from logging import Logger
from typing import Any, Protocol

from langchain.tools import BaseTool, ToolRuntime, tool

from app.agent.context import AgentContext
from app.agent.prompts import RoutingPromptAssembler, RoutingPrompts
from app.errors import GenAIError, TriageCategoryWrongError, TriageError
from app.models.triage import CategorizationResult
from app.settings.triage import Action, Category
from app.utils.logging import getLogger

logger: Logger = getLogger("zammad-ai.agent.routing")

ROUTE_TOOL_NAME: str = "route_request"


class TicketCategorizer(Protocol):
    """Interface for the categorize sub-call of the route tool.

    The production implementation is
    `app.triage.genai_handler.GenAIHandler.categorize_ticket`; tests inject
    scripted fakes.
    """

    async def categorize_ticket(
        self,
        *,
        message: str,
        role_description: str,
        categories: list[Any],
        categories_prompt: str,
        examples: str,
        session_id: str | None = None,
    ) -> CategorizationResult:
        """Categorize a ticket message into one of the configured categories.

        Parameters:
            message (str): Incoming ticket message text.
            role_description (str): Role description used by the categorization prompt.
            categories (list[Any]): Available categories passed into the prompt context.
            categories_prompt (str): Additional category-specific prompt fragment.
            examples (str): In-context examples for the categorization prompt.
            session_id (str | None): Optional trace session id.

        Returns:
            CategorizationResult: Structured categorization result from the model.

        Raises:
            GenAIError: If the provider interaction fails.
        """
        ...


class ActionRuleResolver(Protocol):
    """Interface that resolves the action for a categorization result.

    The protocol mirrors the extracted action-rule evaluation of
    `TriageService.get_action_name`: rules are evaluated for the
    categorization's category, and condition values (for example
    `days_since_request` or `processing_id`) are extracted from the message
    through GenAI sub-calls only when a rule needs them. The production
    implementation is provided by the Dev B extraction; tests inject fakes.
    """

    async def resolve_action(
        self,
        categorization_result: CategorizationResult,
        message: str,
        session_id: str | None = None,
    ) -> str:
        """Resolve the action name for a categorization result.

        Parameters:
            categorization_result (CategorizationResult): The categorization outcome whose category guides rule selection.
            message (str): Text used to extract condition values when a rule needs them.
            session_id (str | None): Session identifier forwarded to GenAI extraction calls.

        Returns:
            str: The chosen action name, or the fallback action name when no rule or matching condition is found.

        Raises:
            GenAIError: If a condition extraction sub-call fails with a provider error.
        """
        ...


def build_route_tool(
    genai_handler: TicketCategorizer,
    assembler: RoutingPromptAssembler,
    action_resolver: ActionRuleResolver,
    categories: list[Category],
    actions_by_name: dict[str, Action],
    no_category: Category,
    no_action: Action,
    max_categorize_attempts: int,
) -> BaseTool:
    """Build the `route_request` tool with its dependencies injected.

    The tool classifies the prepared message via the categorize sub-call,
    resolves the action through the rule resolver, and writes the outcome into
    the run's `AgentContext` (`category`, `action`, `categorization`,
    `categorize_attempts`). The categorize budget is shared across all
    `route_request` calls of a run via `categorize_attempts`.

    Parameters:
        genai_handler (TicketCategorizer): Categorize sub-call, in production the `GenAIHandler`.
        assembler (RoutingPromptAssembler): Prompt seam supplying the composed classification prompt.
        action_resolver (ActionRuleResolver): Action seam resolving the action name for a categorization.
        categories (list[Category]): Configured categories accepted by the classifier.
        actions_by_name (dict[str, Action]): Configured actions by name; unknown resolver names fall back to `no_action`.
        no_category (Category): The configured no-category used for the empty-message fallback.
        no_action (Action): The configured no-action used for the no-category and fallback outcomes.
        max_categorize_attempts (int): Maximum number of categorize sub-calls per run (`pipeline.max_categorize_attempts`).

    Returns:
        BaseTool: The `route_request` tool.
    """
    categories_by_name: dict[str, Category] = {category.name: category for category in categories}
    category_names: set[str] = set(categories_by_name)

    @tool(
        ROUTE_TOOL_NAME,
        description=(
            "Route the ticket request: classify the prepared customer message into one "
            "of the configured categories and resolve the follow-up action. Takes no "
            "arguments. Call this before any submit tool; call it again only when the "
            "request must be re-routed."
        ),
        parse_docstring=False,
        response_format="content",
    )
    async def route_request(runtime: ToolRuntime[AgentContext]) -> str:
        """Classify the prepared message and write category and action into the context.

        Parameters:
            runtime (ToolRuntime[AgentContext]): Tool runtime whose context receives the routing outcome.

        Returns:
            str: Summary of the resolved category, action, confidence, and reasoning for the agent.

        Raises:
            TriageCategoryWrongError: If the categorize budget is exhausted without a valid category.
            TriageError: If the categorize or action-resolution sub-calls fail.
        """
        context = runtime.context
        message: str = context.user_text or ""
        session_id: str | None = context.session_id

        if not message.strip():
            logger.debug("Empty message provided for routing; resolving no-category fallback.")
            fallback = CategorizationResult(
                category=no_category,
                reasoning="Empty message cannot be categorized",
                confidence=1.0,
                extracted_values=None,
            )
            return _store_routing_result(context, fallback, no_category, no_action)

        categorization: CategorizationResult | None = None
        resolved_category: Category | None = None
        last_confidence: float = context.categorization.confidence if context.categorization else 0.0

        while context.categorize_attempts < max_categorize_attempts and categorization is None:
            prompts: RoutingPrompts = assembler.assemble()
            try:
                result: CategorizationResult = await genai_handler.categorize_ticket(
                    message=message,
                    role_description=prompts.role_description,
                    categories=categories,
                    categories_prompt=prompts.categories_prompt,
                    examples=prompts.examples,
                    session_id=session_id,
                )
            except GenAIError as e:
                logger.error("GenAI categorization error during routing.", exc_info=True)
                raise TriageError("Categorization failed due to GenAI error", retryable=e.retryable) from e
            context.categorize_attempts += 1
            last_confidence = result.confidence
            if result.category is not None and result.category.name in category_names:
                resolved_category = categories_by_name[result.category.name]
                categorization = result.model_copy(update={"category": resolved_category})
            else:
                logger.warning(
                    f"Predicted category is invalid or unknown (categorize attempt {context.categorize_attempts})."
                )

        if categorization is None or resolved_category is None:
            raise TriageCategoryWrongError(
                "Predicted category is invalid or unknown",
                confidence=last_confidence,
            )

        if resolved_category.name == no_category.name:
            action: Action = no_action
        else:
            action_name = await _resolve_action(action_resolver, categorization, message, session_id)
            action = actions_by_name.get(action_name, no_action)

        return _store_routing_result(context, categorization, resolved_category, action)

    return route_request


async def _resolve_action(
    action_resolver: ActionRuleResolver,
    categorization: CategorizationResult,
    message: str,
    session_id: str | None,
) -> str:
    """Resolve the action name, mapping resolver failures to a retryable triage error.

    Parameters:
        action_resolver (ActionRuleResolver): The action seam to consult.
        categorization (CategorizationResult): The validated categorization outcome.
        message (str): Text used to extract condition values when a rule needs them.
        session_id (str | None): Session identifier forwarded to GenAI extraction calls.

    Returns:
        str: The resolved action name.

    Raises:
        TriageError: If the resolver fails, retryable for GenAI provider errors.
    """
    try:
        return await action_resolver.resolve_action(categorization, message, session_id)
    except GenAIError as e:
        logger.error("GenAI action resolution error during routing.", exc_info=True)
        raise TriageError("Action resolution failed due to GenAI error", retryable=e.retryable) from e
    except Exception as e:
        logger.error("Unexpected error during action resolution.", exc_info=True)
        raise TriageError("Action resolution failed due to unexpected error", retryable=True) from e


def _store_routing_result(
    context: AgentContext,
    categorization: CategorizationResult,
    category: Category,
    action: Action,
) -> str:
    """Write the routing outcome into the context and return the agent-facing summary.

    Parameters:
        context (AgentContext): The run's agent context receiving the routing outcome.
        categorization (CategorizationResult): The validated categorization outcome.
        category (Category): The bound category written to the context.
        action (Action): The resolved action.

    Returns:
        str: Summary of the resolved category, action, confidence, and reasoning for the agent.
    """
    context.category = category
    context.action = action
    context.categorization = categorization
    logger.debug(f"Routed request to category '{category.name}' with action '{action.name}'.")
    return (
        f"Routed to category '{category.name}' "
        f"(confidence {categorization.confidence:.2f}) with action '{action.name}' "
        f"({action.type.value}). Reasoning: {categorization.reasoning}"
    )


__all__: list[str] = [
    "ROUTE_TOOL_NAME",
    "ActionRuleResolver",
    "TicketCategorizer",
    "build_route_tool",
]
