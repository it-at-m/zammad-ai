"""GenAI handler for all LangChain-based triage model interactions.

This module centralizes language-model invocation for triage-related workflows.
It validates prompt configuration, builds durable structured-output chains, and
executes calls with Langfuse tracing metadata.
"""

from logging import Logger
from typing import Any, TypeVar

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langfuse import propagate_attributes
from langfuse.model import PromptClient

from app.errors import classify_provider_error
from app.models.triage import CategorizationResult, DaysSinceRequestResponse, ProcessingIdResponse
from app.observe import LangfuseClient
from app.observe.langfuse import generate_session_id
from app.settings.genai import GenAIProviderSettings
from app.utils.genai_provider import get_chat_model
from app.utils.langchain import extract_structured_response, with_recursion_limit
from app.utils.logging import getLogger

logger: Logger = getLogger("zammad-ai.genai_handler")

T = TypeVar("T")

StructuredAgent = Any


class GenAIHandler:
    """Execute triage-related GenAI operations via reusable LangChain chains.

    The handler validates required prompts at initialization time, configures the
    selected chat model, and pre-builds structured-output chains for each triage
    operation to avoid rebuilding chain objects on every request.
    """

    REQUIRED_PROMPT_KEYS = {"triage", "days_since_request", "processing_id"}

    def __init__(
        self,
        genai_settings: GenAIProviderSettings,
        prompts: dict[str, str],
        categories_langfuse_prompt: PromptClient | None = None,
        langfuse_client: LangfuseClient | None = None,
        tags: list[str] | None = None,
    ) -> None:
        """Initialize model configuration and durable operation chains.

        Args:
            genai_settings: GenAI settings containing SDK, model, retry, and
                reasoning configuration.
            prompts: Mapping of prompt keys to prompt template strings.
            categories_langfuse_prompt: Optional Langfuse prompt reference used to
                link the categorization generation to a prompt version in Langfuse.
            langfuse_client: Optional shared Langfuse client used for tracing. When
                None, no callbacks are attached to the chains and invocations are
                not traced.
            tags: Optional tags applied to every Langfuse trace created by this
                handler, for example the usecase name to make traces filterable
                by usecase in Langfuse.

        Raises:
            ValueError: If prompts are missing/empty or the configured SDK is
                not supported.
        """
        self.langfuse_client: LangfuseClient | None = langfuse_client
        self.tags: list[str] = [tag for tag in (tags or []) if tag]
        self.categories_langfuse_prompt = categories_langfuse_prompt

        # Validate that prompts are properly configured
        if not prompts:
            error_msg = "Prompts dictionary cannot be empty."
            logger.error(error_msg)
            raise ValueError(error_msg)

        missing_keys = self.REQUIRED_PROMPT_KEYS - set(prompts)
        if missing_keys:
            error_msg = f"Missing required prompt keys: {', '.join(sorted(missing_keys))}."
            logger.error(error_msg)
            raise ValueError(error_msg)

        empty_required_keys: list[str] = [
            key
            for key in sorted(self.REQUIRED_PROMPT_KEYS)
            if not isinstance(prompts.get(key), str) or not prompts[key].strip()
        ]
        if empty_required_keys:
            error_msg = (
                "Empty prompt values for required keys: "
                f"{', '.join(empty_required_keys)}. "
                "Required system prompts must be non-empty strings."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        # Initialize LLM via provider factory.
        self.chat_model = get_chat_model(genai_settings, "triage")

        # Build durable chains once so each operation reuses the same chain instance.
        self._categorization_chain = self._build_chain(
            prompt=prompts["triage"],
            output_schema=CategorizationResult,
            langfuse_prompt=self.categories_langfuse_prompt,
        )
        # Categorization chains bound to assembled prompt payloads (see
        # `categorize_ticket`), built lazily and cached per prompt payload.
        self._categorization_chain_overrides: dict[tuple[str, str | None, int | None], StructuredAgent] = {}
        self._days_since_request_chain = self._build_chain(
            prompt=prompts["days_since_request"], output_schema=DaysSinceRequestResponse
        )
        self._processing_id_chain = self._build_chain(
            prompt=prompts["processing_id"], output_schema=ProcessingIdResponse
        )

        logger.info("GenAI handler initialized", extra={"stage": "startup"})

    async def categorize_ticket(
        self,
        *,
        message: str,
        role_description: str,
        categories: list[Any],
        categories_prompt: str,
        examples: str,
        session_id: str | None = None,
        system_prompt: str | None = None,
        langfuse_prompt: PromptClient | None = None,
    ) -> CategorizationResult:
        """Categorize a ticket message into one of the configured categories.

        Args:
            message: Incoming ticket message text.
            role_description: Role description used by the categorization prompt.
            categories: Available categories passed into the prompt context.
            categories_prompt: Additional category-specific prompt fragment.
            examples: In-context examples for the categorization prompt.
            session_id: Optional trace session id.
            system_prompt: Optional assembled classification system prompt overriding the
                configured `triage` template; None keeps the configured chain.
            langfuse_prompt: Optional Langfuse prompt reference linked to the categorization
                trace; used only together with `system_prompt`.

        Returns:
            Structured categorization result from the model.
        """
        session_id, config = self._build_runnable_config(session_id=session_id, run_name="categorize_ticket")
        chain = (
            self._categorization_chain
            if system_prompt is None
            else self._categorization_chain_for(system_prompt, langfuse_prompt)
        )

        try:
            logger.debug("Categorization invocation started", extra={"stage": "categorize_ticket"})
            with propagate_attributes(session_id=session_id, tags=self.tags or None):
                response: CategorizationResult = await self._ainvoke_structured_agent(
                    structured_agent=chain,
                    input={
                        "text": message,
                        "role_description": role_description,
                        "categories": categories,
                        "categories_prompt": categories_prompt,
                        "examples": examples,
                    },
                    config=config,
                    expected_type=CategorizationResult,
                )
            logger.debug("Categorization invocation finished", extra={"stage": "categorize_ticket"})
            return response
        except Exception as e:
            logger.error("Error during GenAI invocation for categorization", exc_info=True)
            classified = classify_provider_error(e)
            raise classified from e

    def _categorization_chain_for(self, system_prompt: str, langfuse_prompt: PromptClient | None) -> StructuredAgent:
        """Return the categorization chain for an assembled prompt, building and caching it on first use.

        Args:
            system_prompt: The assembled classification system prompt.
            langfuse_prompt: Optional Langfuse prompt reference linked to the prompt runnable.

        Returns:
            A prompt template and agent that return a validated structured response.
        """
        key = (
            system_prompt,
            langfuse_prompt.name if langfuse_prompt else None,
            langfuse_prompt.version if langfuse_prompt else None,
        )
        chain = self._categorization_chain_overrides.get(key)
        if chain is None:
            chain = self._build_chain(
                prompt=system_prompt,
                output_schema=CategorizationResult,
                langfuse_prompt=langfuse_prompt,
            )
            self._categorization_chain_overrides[key] = chain
        return chain

    async def extract_days_since_request(
        self, *, message: str, today: str, session_id: str | None = None
    ) -> DaysSinceRequestResponse:
        """Extract days-since-request information from a ticket message.

        Args:
            message: Incoming ticket message text.
            today: Current date representation used for date-relative extraction.
            session_id: Optional trace session id.

        Returns:
            Structured response containing extracted day offset information.
        """
        session_id, config = self._build_runnable_config(session_id=session_id, run_name="extract_days_since_request")

        try:
            logger.debug("Days-since-request invocation started", extra={"stage": "extract_days_since_request"})
            with propagate_attributes(session_id=session_id, tags=self.tags or None):
                response: DaysSinceRequestResponse = await self._ainvoke_structured_agent(
                    structured_agent=self._days_since_request_chain,
                    input={
                        "text": message,
                        "today": today,
                    },
                    config=config,
                    expected_type=DaysSinceRequestResponse,
                )
            logger.debug("Days-since-request invocation finished", extra={"stage": "extract_days_since_request"})
            return response
        except Exception as e:
            logger.error("Error during GenAI invocation for days since request extraction", exc_info=True)
            classified = classify_provider_error(e)
            raise classified from e

    async def extract_processing_id(self, *, message: str, session_id: str | None = None) -> ProcessingIdResponse:
        """Extract a processing identifier from a ticket message.

        Args:
            message: Incoming ticket message text.
            session_id: Optional trace session id.

        Returns:
            Structured response containing the extracted processing id.
        """
        session_id, config = self._build_runnable_config(session_id=session_id, run_name="extract_processing_id")

        try:
            logger.debug("Processing-id invocation started", extra={"stage": "extract_processing_id"})
            with propagate_attributes(session_id=session_id, tags=self.tags or None):
                response: ProcessingIdResponse = await self._ainvoke_structured_agent(
                    structured_agent=self._processing_id_chain,
                    input={
                        "text": message,
                    },
                    config=config,
                    expected_type=ProcessingIdResponse,
                )
            logger.debug("Processing-id invocation finished", extra={"stage": "extract_processing_id"})
            return response
        except Exception as e:
            logger.error("Error during GenAI invocation for processing id extraction", exc_info=True)
            classified = classify_provider_error(e)
            raise classified from e

    def _build_chain(
        self,
        prompt: str,
        output_schema: type[T],
        langfuse_prompt: PromptClient | None = None,
    ) -> StructuredAgent:
        """Create a reusable ToolStrategy agent for one structured prompt.

        Args:
            prompt: The prompt to use.
            output_schema: Pydantic model used for strict structured output parsing.
            langfuse_prompt: Optional Langfuse prompt reference to attach to the prompt runnable.

        Returns:
            A prompt template and agent that return a validated structured response.

        Raises:
            KeyError: If prompt_key is not present in configured prompts.
        """
        if not prompt.strip():
            raise ValueError("Prompt template cannot be empty.")

        prompt_template = ChatPromptTemplate(
            messages=[
                ("system", prompt),
                ("user", "{text}"),
            ]
        )

        if langfuse_prompt is not None:
            prompt_template = prompt_template.with_config(metadata={"langfuse_prompt": langfuse_prompt})

        agent = create_agent(
            model=self.chat_model,
            tools=[],
            system_prompt=(
                f"You must finish by calling exactly one structured response tool for the "
                f"{output_schema.__name__} schema. Do not answer with free text, markdown, or raw JSON."
            ),
            response_format=ToolStrategy(
                schema=output_schema,
                tool_message_content="Structured triage response has been generated.",
            ),
        )
        return prompt_template | RunnableLambda(lambda prompt_value: {"messages": prompt_value.to_messages()}) | agent

    async def _ainvoke_structured_agent(
        self,
        *,
        structured_agent: StructuredAgent,
        input: dict[str, Any],
        config: RunnableConfig,
        expected_type: type[T],
    ) -> T:
        """Render a prompt, invoke a ToolStrategy agent, and return its structured response."""
        agent_result: dict[str, Any] = await structured_agent.ainvoke(
            input=input,
            config=with_recursion_limit(config),
        )
        return extract_structured_response(agent_result, expected_type)

    def _build_runnable_config(self, session_id: str | None, run_name: str | None = None) -> tuple[str, RunnableConfig]:
        """Resolve session id and build runnable tracing configuration.

        Args:
            session_id: Optional external session identifier.
            run_name: Optional LangChain run name used as the trace tree name of
                the invoked chain (for example `categorize_ticket`).

        Returns:
            Tuple of resolved session id and LangChain runnable configuration.
            Without an injected Langfuse client the config carries no callbacks,
            so the invocation is not traced.
        """
        resolved_session_id: str | None = session_id.strip() if session_id is not None else None
        if not resolved_session_id:
            resolved_session_id = generate_session_id()

        if self.langfuse_client is None:
            return resolved_session_id, RunnableConfig()
        return (
            resolved_session_id,
            self.langfuse_client.build_config(session_id=resolved_session_id, run_name=run_name),
        )
