"""Agent service facade.

Single entry point that replaces the dissolved orchestration —
`TriageService.perform_triage` / `predict_category` / `get_action_name`,
`AnswerService.generate_answer` / `_judge_and_repair`, and the GenAI parts of
`ActionService.get_answer` — with one agentic loop per ticket.

Exception contract (frozen): only `AppError` subclasses cross this facade boundary,
and they propagate unchanged so `app.kafka.helper.classify_exception` and the
ActionService blocked-answer handling keep working:

- `TriageCategoryWrongError`: raised after in-tool categorize retries are exhausted,
  carrying the last model confidence. `classify_exception` maps it to NACK_RETRY when
  the confidence is below `triage.category_wrong_retry_confidence_threshold`, else to
  ACK_DROP.
- `TriageError`: routing failures (GenAI errors, Zammad attachment fetch, guardrail
  evaluation); the `retryable` flag is preserved, so retryable causes map to NACK_RETRY.
- `GuardrailBlockedError`: raised by `run_answer` when the input or the generated
  response is blocked; the API maps it to an HTTP error exactly like the legacy
  `ActionService.get_answer`. `run_ticket` and `run_triage` do not propagate it:
  they map a block to the legacy outcome instead (the no-category triage fallback
  for input blocks, a `NoAnswerPossible` payload for blocked responses), so
  ActionService posts the no-answer internal note through its regular no-answer
  branch and Kafka/polling classification is unaffected.
- `AnswerError`: answer loop failures; retryable, so it maps to NACK_RETRY.

Unexpected non-AppError exceptions are wrapped into typed AppErrors by the
implementation, exactly as the dissolved services do today.
"""

from dataclasses import dataclass
from logging import Logger
from time import perf_counter
from typing import Any

from langchain.messages import HumanMessage
from langchain.tools import BaseTool
from langchain_core.runnables import RunnableConfig
from langfuse.model import PromptClient

from app.agent.context import AgentContext
from app.agent.context_middleware import build_kb_context
from app.agent.graph import (
    MISSING_ROUTING_REASONING,
    build_agent_graph,
    build_agent_loop,
    build_triage_graph,
    no_action_answer,
)
from app.agent.prompts import ConfiguredRoutingPromptAssembler
from app.agent.retrieval import build_law_tool, search_dlf, search_knowledgebase
from app.agent.routing import RuleActionResolver, build_route_tool
from app.agent.tools import build_submit_tools
from app.answer.dlf import DLFClient
from app.answer.formatting import format_answer
from app.answer.judge import JudgeHandler
from app.answer.knowledgebase import QdrantKBClient
from app.errors import (
    ActionExecutionError,
    AnswerError,
    AppError,
    GuardrailBlockedError,
    TriageError,
    ZammadRetryableError,
)
from app.guardrails import GuardrailService, get_guardrail_service
from app.metrics import (
    ANSWER_RUN_DURATION_SECONDS,
    ANSWER_RUNS_IN_PROGRESS,
    TRIAGE_RUN_DURATION_SECONDS,
    TRIAGE_RUNS_IN_PROGRESS,
)
from app.models.answer import AnswerCandidate, AnswerResult, NoAnswerPossible
from app.models.triage import TriageResult
from app.models.zammad import ZammadTicket
from app.observe.langfuse import LangfuseClient, LangfuseError, generate_session_id
from app.preparser.service import PreparserService, get_preparser_service
from app.settings import ZammadAISettings
from app.settings.answer import PromptSourceConfig
from app.settings.triage import Action, Category
from app.settings.zammad import ZammadAPISettings, ZammadEAISettings
from app.triage.genai_handler import GenAIHandler
from app.utils.context_builders import (
    build_answer_context,
    build_judge_context,
    build_triage_context,
    merge_contexts,
)
from app.utils.genai_provider import get_chat_model
from app.utils.jinja2 import get_template_renderer
from app.utils.langchain import with_recursion_limit
from app.utils.laws import build_law_tool_name
from app.utils.logging import getLogger
from app.utils.paths import get_prompts_dir
from app.utils.prompts import load_prompt, resolve_prompt_config
from app.zammad import BaseZammadClient, ZammadAPIClient, ZammadConnectionError, ZammadEAIClient

logger: Logger = getLogger("zammad-ai.agent.service")

# Legacy parity: the exact reasoning `ActionService.execute_action` used for the
# blocked-answer internal note before the guardrail evaluation moved into the loop.
BLOCKED_ANSWER_REASONING = (
    "Guardrails blocked the input, so no automated answer could be generated. "
    "The request is therefore treated as no-answer."
)


@dataclass(slots=True)
class PipelineResult:
    """Finished outcome of one full ticket run through the agentic pipeline.

    Attributes:
        triage (TriageResult): Resolved category, action, reasoning, confidence, and
            extracted values; `user_text` is the preparsed (and possibly
            attachment-extended) ticket message the loop operated on.
        answer (AnswerResult): Final answer payload (`AnswerCandidate`,
            `StaticAnswer`, or `NoAnswerPossible`) plus the request-local Langfuse
            trace id.
    """

    triage: TriageResult
    answer: AnswerResult


class AgentService:
    """Facade over the agentic loop, consumed by the registry, API, Kafka, and polling perimeter.

    One instance per usecase runtime. Owns prompt assembly (via the
    `RoutingPromptAssembler` seam), the compiled graph, metrics, and cleanup.
    """

    def __init__(
        self,
        settings: ZammadAISettings,
        guardrail_service: GuardrailService | None = None,
        preparser_service: PreparserService | None = None,
        zammad_client: BaseZammadClient | None = None,
    ) -> None:
        """Initialize the facade with settings and optionally injected dependencies.

        Dependencies that are not injected are created internally from `settings`,
        mirroring the existing service construction patterns. The constructor wires
        the route tool (prompt assembly seam, GenAI handler, extracted rule
        resolver), resolves the answer-side prompts, builds the retrieval clients,
        and compiles the three mode graphs sharing one middleware stack.

        Parameters:
            settings (ZammadAISettings): Configuration for the usecase this facade serves.
            guardrail_service (GuardrailService | None): Guardrail service for the entry
                and response guardrail nodes; created from settings when None.
            preparser_service (PreparserService | None): Preparser applied to the ticket
                message on the entry path; created from settings when None.
            zammad_client (BaseZammadClient | None): Zammad client for attachment
                fetching on the entry path; created from settings when None.

        Raises:
            ValueError: If triage settings are missing or the Zammad settings type is
                unsupported.
            AnswerError: If an answer-side prompt cannot be fetched from Langfuse.
        """
        triage = settings.triage
        if triage is None:
            raise ValueError("Triage settings are required but not configured")
        self.settings: ZammadAISettings = settings
        self.langfuse_tags: list[str] = [settings.usecase.name]
        self.langfuse_client: LangfuseClient | None = (
            LangfuseClient(tags=self.langfuse_tags) if settings.langfuse_enabled else None
        )

        # Entry-path dependencies (injected or created from settings).
        self.guardrail_service: GuardrailService = (
            guardrail_service if guardrail_service is not None else get_guardrail_service()
        )
        self.preparser_service: PreparserService = (
            preparser_service if preparser_service is not None else get_preparser_service()
        )
        self.max_user_text_length: int = settings.max_user_text_length
        if zammad_client is not None:
            self.zammad_client: BaseZammadClient = zammad_client
        elif isinstance(settings.zammad, ZammadAPISettings):
            self.zammad_client = ZammadAPIClient(settings=settings.zammad)
        elif isinstance(settings.zammad, ZammadEAISettings):
            self.zammad_client = ZammadEAIClient(settings=settings.zammad)
        else:
            raise ValueError("Invalid type for Zammad settings in configuration")

        # Route tool wiring: prompt assembly seam, GenAI handler, extracted rules.
        self.assembler = ConfiguredRoutingPromptAssembler(settings, langfuse_client=self.langfuse_client)
        self.routing_prompts = self.assembler.assemble()
        self.genai_handler = GenAIHandler(
            genai_settings=settings.genai,
            prompts=self._build_genai_prompts(settings),
            categories_langfuse_prompt=self.routing_prompts.langfuse_prompt,
            langfuse_client=self.langfuse_client,
            tags=self.langfuse_tags,
        )
        actions_by_name = {action.name: action for action in triage.actions}
        categories_by_name = {category.name: category for category in triage.categories}
        self.no_category: Category = categories_by_name[triage.no_category_name]
        self.no_action = actions_by_name[triage.no_action_name]
        self.actions_by_name = actions_by_name
        self.route_tool = build_route_tool(
            genai_handler=self.genai_handler,
            assembler=self.assembler,
            action_resolver=RuleActionResolver(
                handler=self.genai_handler,
                action_rules=triage.action_rules,
                no_category_name=triage.no_category_name,
                no_action_name=triage.no_action_name,
            ),
            categories=triage.categories,
            actions_by_name=actions_by_name,
            no_category=self.no_category,
            no_action=self.no_action,
            max_categorize_attempts=settings.pipeline.max_categorize_attempts,
        )

        # Answer-side models and prompts.
        self.answer_chat_model = get_chat_model(settings.genai, "answer")
        self.format_chat_model = get_chat_model(settings.genai, "format")
        self.agent_prompt, self.agent_prompt_version, self.agent_langfuse_prompt = self._resolve_prompt(
            settings.answer.agent_prompt,
            "agent system prompt",
        )
        self.format_prompt, self.format_prompt_version, self.format_langfuse_prompt = self._resolve_prompt(
            settings.answer.format_prompt,
            "format prompt",
        )
        judge_settings = settings.answer.judge
        self.judge_handler: JudgeHandler | None = None
        self.judge_prompt_version: int | None = None
        if judge_settings.enabled:
            judge_prompt, self.judge_prompt_version, judge_langfuse_prompt = self._resolve_prompt(
                judge_settings.prompt, "judge prompt"
            )
            self.judge_handler = JudgeHandler(
                genai_settings=settings.genai,
                prompt=judge_prompt,
                langfuse_client=self.langfuse_client,
                langfuse_prompt=judge_langfuse_prompt,
                tags=self.langfuse_tags,
            )
            logger.info("Judge handler initialized and enabled for answer evaluation and repair.")
        self.repair_prompt = ""
        if judge_settings.enabled:
            self.repair_prompt, _, _ = self._resolve_prompt(judge_settings.repair_prompt, "judge repair prompt")

        # Retrieval clients and tools.
        self.qdrant_kb_client = QdrantKBClient(
            genai_settings=settings.genai,
            qdrant_settings=settings.answer.qdrant,
        )
        self.dlf_client: DLFClient | None = (
            DLFClient(
                dlf_settings=settings.answer.dlf,
                guardrail_service=self.guardrail_service,
            )
            if settings.answer.dlf is not None
            else None
        )
        retrieval_tools: list[BaseTool] = [search_knowledgebase]
        if settings.answer.dlf is not None:
            retrieval_tools.append(search_dlf)
        for law in settings.answer.laws:
            retrieval_tools.append(build_law_tool(law))
        law_ids_by_tool_name = {build_law_tool_name(law.id): law.id for law in settings.answer.laws}

        # One loop per mode; the middleware stack is identical, only the tool set differs.
        submit_tools = build_submit_tools()
        triage_submit_tools = [tool for tool in submit_tools if tool.name == "submit_triage"]
        self.ticket_graph = build_agent_graph(
            loop=self._build_loop(retrieval_tools + [self.route_tool] + submit_tools, law_ids_by_tool_name),
            guardrail_service=self.guardrail_service,
            kb_context_builder=build_kb_context,
            query_model=self.answer_chat_model,
            judge_handler=self.judge_handler,
            repair_prompt=self.repair_prompt,
            max_repairs=judge_settings.max_repairs,
            max_agent_turns=settings.pipeline.max_agent_turns,
            format_answer=self._format_answer,
            ai_answer_disclaimer=settings.answer.ai_answer_disclaimer or None,
            zammad_base_url=str(settings.zammad.base_url),
            knowledge_base_id=settings.zammad.knowledge_base_id,
        )
        self.triage_graph = build_triage_graph(
            loop=self._build_loop(
                [self.route_tool] + triage_submit_tools, law_ids_by_tool_name, include_knowledgebase=False
            ),
            guardrail_service=self.guardrail_service,
        )
        self.answer_graph = build_agent_graph(
            loop=self._build_loop(retrieval_tools + submit_tools, law_ids_by_tool_name),
            guardrail_service=self.guardrail_service,
            kb_context_builder=build_kb_context,
            query_model=self.answer_chat_model,
            judge_handler=self.judge_handler,
            repair_prompt=self.repair_prompt,
            max_repairs=judge_settings.max_repairs,
            max_agent_turns=settings.pipeline.max_agent_turns,
            format_answer=self._format_answer,
            ai_answer_disclaimer=settings.answer.ai_answer_disclaimer or None,
            zammad_base_url=str(settings.zammad.base_url),
            knowledge_base_id=settings.zammad.knowledge_base_id,
        )

        logger.info("Agent service initialized successfully.")

    async def run_ticket(self, ticket: ZammadTicket, *, session_id: str | None = None) -> PipelineResult:
        """Run one ticket through the full agentic pipeline and return the finished result.

        Entry path: preparse, attachment parsing and truncation (moved verbatim from
        `TriageService.perform_triage`), one input guardrail evaluation, and the KB
        seed. Then a single `create_agent` run decides when to route and what to
        retrieve, and the fixed judge/repair, response-guardrails, and format nodes
        finish the run. No Zammad I/O happens inside the loop; the caller consumes
        the returned result.

        Parameters:
            ticket (ZammadTicket): Ticket to process; the first article's text and
                attachments feed the loop.
            session_id (str | None): Langfuse session id to reuse for retry
                continuity; a new one is generated when None.

        Returns:
            PipelineResult: The resolved triage outcome and the finished answer payload.

        Raises:
            TriageCategoryWrongError: After in-tool categorize retries are exhausted,
                carrying the last confidence.
            TriageError: Routing failed (GenAI, Zammad, guardrail evaluation failure);
                the retryable flag is preserved.
            AnswerError: The answer loop failed; retryable.

        Note:
            Guardrail blocks do not raise: a blocked input yields the no-category
            triage fallback and a blocked response yields a `NoAnswerPossible`
            payload (legacy outcome; see `_blocked_pipeline_result`).
        """
        logger.debug(f"Number of articles in ticket {ticket.id}: {len(ticket.articles)}")
        if len(ticket.articles) == 0:
            logger.warning(f"No articles found for ticket {ticket.id}, returning no_category and no_action")
            triage_result = TriageResult(
                user_text="",
                session_id=None,
                category=self.no_category,
                reasoning="No articles found",
                confidence=1.0,
                action=self.no_action,
                extracted_values=None,
            )
            return PipelineResult(
                triage=triage_result,
                answer=AnswerResult(response=no_action_answer(self.no_action, self.no_category.name), trace_id=None),
            )

        customer_message: str = ticket.articles[0].text

        # Run preparser first (may be a no-op when disabled)
        # Important: Preparse BEFORE any truncation to keep behavior consistent
        # with API helpers and ensure TablePreparser sees the full message.
        try:
            customer_message = self.preparser_service.preparse(customer_message)
        except Exception:
            logger.error("Preparser failed during triage; continuing with original message", exc_info=True)

        # Enforce max length on the preparsed string
        if len(customer_message) > self.max_user_text_length:
            logger.warning(
                f"Customer message for ticket {ticket.id} exceeds max_user_text_length={self.max_user_text_length} and will be truncated for triage processing"
            )
            customer_message = customer_message[: self.max_user_text_length]

        attachments = ticket.articles[0].attachments or []
        if self.settings.zammad.document_parsing.mode == "off":
            logger.debug("Document parsing is turned off, skipping attachment content.")
            customer_message += f"\n\n{len(attachments)} attachments were included."
        else:
            for attachment in attachments:
                try:
                    data: str | None = await self.zammad_client.fetch_ticket_attachment_data(
                        ticket_id=ticket.id,
                        article_id=ticket.articles[0].id,
                        attachment=attachment,
                    )
                except (ZammadRetryableError, ZammadConnectionError) as e:
                    logger.error("Error connecting to Zammad while fetching attachment", exc_info=True)
                    raise TriageError("Triage failed due to Zammad connection error", retryable=True) from e
                if not data:
                    logger.warning(
                        f"Failed to fetch data for attachment {attachment.filename} in ticket {ticket.id}, skipping attachment content."
                    )
                    continue

                attachment_message = (
                    f"\n\nAttachment: {attachment.filename}\nContent:\n{data}\nEnd of {attachment.filename}.\n"
                )
                remaining_length: int = self.max_user_text_length - len(customer_message)
                if remaining_length <= 0:
                    logger.warning(
                        f"Customer message for ticket {ticket.id} already reached max_user_text_length={self.max_user_text_length}; stopping attachment processing"
                    )
                    break
                if len(attachment_message) > remaining_length:
                    logger.warning(
                        f"Truncating attachment {attachment.filename} for ticket {ticket.id} to keep customer_message within max_user_text_length={self.max_user_text_length}"
                    )
                    customer_message += attachment_message[:remaining_length]
                    break

                customer_message += attachment_message

        if not session_id:
            session_id = generate_session_id()

        return await self._run_ticket_graph(customer_message, session_id)

    async def run_ticket_text(self, text: str, session_id: str | None = None) -> PipelineResult:
        """Run one ticket through the full agentic pipeline from raw customer text.

        Serves `/api/v1/ticket`. The entry path matches `run_ticket` (preparse,
        truncation, input guardrails, KB seed) minus the ticket-article and
        attachment handling, which require a Zammad ticket; the graph, judge,
        format, and response-guardrail behavior is identical.

        Parameters:
            text (str): Raw customer message to process.
            session_id (str | None): Langfuse session id to reuse for retry
                continuity; a new one is generated when None.

        Returns:
            PipelineResult: The resolved triage outcome and the finished answer payload.

        Raises:
            TriageCategoryWrongError: After in-tool categorize retries are exhausted,
                carrying the last confidence.
            TriageError: Routing failed (GenAI, guardrail evaluation failure); the
                retryable flag is preserved.
            AnswerError: The answer loop failed; retryable.

        Note:
            Guardrail blocks do not raise: they map to the legacy no-answer outcome
            (see `_blocked_pipeline_result`), mirroring `run_ticket`.
        """
        if not text.strip():
            logger.warning("Empty message provided for the ticket pipeline")
            return PipelineResult(
                triage=TriageResult(
                    user_text=text,
                    session_id=session_id,
                    category=self.no_category,
                    action=self.no_action,
                    reasoning="Empty message cannot be categorized",
                    confidence=1.0,
                    extracted_values=None,
                ),
                answer=AnswerResult(response=no_action_answer(self.no_action, self.no_category.name), trace_id=None),
            )

        # Run preparser first (may be a no-op when disabled), mirroring run_ticket.
        try:
            prepared_text: str = self.preparser_service.preparse(text)
        except Exception:
            logger.error("Preparser failed during ticket processing; continuing with original message", exc_info=True)
            prepared_text = text

        if len(prepared_text) > self.max_user_text_length:
            logger.warning(
                f"User text exceeds max_user_text_length={self.max_user_text_length} and will be truncated for ticket processing"
            )
            prepared_text = prepared_text[: self.max_user_text_length]

        if not session_id:
            session_id = generate_session_id()

        return await self._run_ticket_graph(prepared_text, session_id)

    async def _run_ticket_graph(self, customer_message: str, session_id: str) -> PipelineResult:
        """Invoke the ticket graph on the prepared message and map the context to the result.

        Parameters:
            customer_message (str): The prepared (preparsed, truncated, attachment-extended) message.
            session_id (str): The run's Langfuse session id.

        Returns:
            PipelineResult: The resolved triage outcome and the finished answer payload.

        Raises:
            TriageError: The graph run failed, or the loop finished without an answer
                payload; retryable.
        """
        context = self._build_context(customer_message, session_id)
        trace_id = generate_session_id().replace("-", "") if self.langfuse_client is not None else None
        try:
            await self.ticket_graph.ainvoke(
                {"messages": [HumanMessage(content=customer_message)]},
                config=with_recursion_limit(self._build_config(session_id, trace_id=trace_id), self.settings),
                context=context,
            )
        except GuardrailBlockedError as e:
            return self._blocked_pipeline_result(context, customer_message, session_id, e, trace_id=trace_id)
        except AppError:
            raise
        except Exception as e:
            logger.error("Agent pipeline failed.", exc_info=True)
            raise TriageError("Agent pipeline failed", retryable=True) from e
        triage_result = self._triage_result_from_context(context, customer_message, session_id)
        payload = context.submitted_answer
        if payload is None:
            raise TriageError("The agent loop finished without an answer payload", retryable=True)
        return PipelineResult(triage=triage_result, answer=AnswerResult(response=payload, trace_id=trace_id))

    async def run_triage(self, text: str, session_id: str | None = None) -> TriageResult:
        """Run the loop in triage mode and return only the routing outcome.

        Serves `/api/v1/triage`. The loop runs with only `route_request` and
        `submit_triage` available; retrieval and answer tools are hidden and the
        submit schema is the triage result.

        Parameters:
            text (str): Preparsed customer message to classify.
            session_id (str | None): Langfuse session id; a new one is generated
                when None.

        Returns:
            TriageResult: Resolved category, action, reasoning, confidence, and
            extracted values.

        Raises:
            TriageCategoryWrongError: After in-tool categorize retries are exhausted,
                carrying the last confidence.
            TriageError: Routing failed (GenAI, guardrail evaluation); the
                retryable flag is preserved.

        Note:
            A blocked input does not raise: it resolves the legacy no-category
            fallback result, exactly like `predict_category` did.
        """
        if not text.strip():
            logger.warning("Empty message provided for triage")
            return TriageResult(
                user_text=text,
                session_id=session_id,
                category=self.no_category,
                action=self.no_action,
                reasoning="Empty message cannot be categorized",
                confidence=1.0,
                extracted_values=None,
            )

        if len(text) > self.max_user_text_length:
            logger.warning(
                f"User text exceeds max_user_text_length={self.max_user_text_length} and will be truncated for triage processing"
            )
            text = text[: self.max_user_text_length]

        if not session_id:
            session_id = generate_session_id()

        context = self._build_context(text, session_id)
        TRIAGE_RUNS_IN_PROGRESS.inc()
        started_at = perf_counter()
        outcome = "success"
        try:
            await self.triage_graph.ainvoke(
                {"messages": [HumanMessage(content=text)]},
                config=with_recursion_limit(self._build_config(session_id), self.settings),
                context=context,
            )
        except GuardrailBlockedError:
            outcome = "blocked"
            logger.warning("Guardrails blocked the triage request; returning the no-category fallback.")
            return TriageResult(
                user_text=text,
                session_id=session_id,
                category=self.no_category,
                action=self.no_action,
                reasoning="Guardrails blocked the input, so no categorization was performed.",
                confidence=1.0,
                extracted_values=None,
            )
        except AppError:
            outcome = "error"
            raise
        except Exception as e:
            outcome = "error"
            logger.error("Triage run failed.", exc_info=True)
            raise TriageError("Triage run failed", retryable=True) from e
        finally:
            TRIAGE_RUN_DURATION_SECONDS.labels(outcome=outcome).observe(perf_counter() - started_at)
            TRIAGE_RUNS_IN_PROGRESS.dec()
        return self._triage_result_from_context(context, text, session_id)

    async def run_answer(
        self,
        category: str,
        action: str,
        text: str,
        session_id: str | None = None,
        ticket_id: int | None = None,
    ) -> AnswerResult:
        """Run the loop in answer mode with a pre-resolved category and action.

        Serves `/api/v1/answer`, replacing the GenAI parts of
        `ActionService.get_answer`. The given category and action seed the context so
        the submit gate is satisfied; the entry guardrail evaluation, the loop, the
        judge/repair bounds, the response guardrails, and formatting all behave as in
        `run_ticket`. `NoAction` and `StaticAnswer` actions resolve deterministically
        without model involvement.

        Parameters:
            category (str): Name of the pre-resolved category.
            action (str): Name of the pre-resolved action.
            text (str): Preparsed user text to answer.
            session_id (str | None): Langfuse session id; a new one is generated
                when None.
            ticket_id (int | None): Ticket id used for log and guardrail messages only.

        Returns:
            AnswerResult: Final answer payload (`AnswerCandidate`, `StaticAnswer`, or
            `NoAnswerPossible`) plus the request-local Langfuse trace id.

        Raises:
            ActionExecutionError: If no action is found with the given name.
            GuardrailBlockedError: Input or generated response blocked by guardrails.
            AnswerError: The answer loop failed; retryable.
        """
        if len(text) > self.max_user_text_length:
            logger.warning(
                f"User text for ticket {ticket_id if ticket_id is not None else 'unknown'} exceeds max_user_text_length={self.max_user_text_length} and will be truncated for answer generation"
            )
            text = text[: self.max_user_text_length]

        action_obj = self.actions_by_name.get(action)
        if action_obj is None:
            raise ActionExecutionError(f"No action found with name: {action}", retryable=False)

        if not session_id:
            session_id = generate_session_id()

        # The category is passed through as prompt context exactly like the legacy
        # `ActionService.get_answer`, which never validated the category name; a
        # synthetic category keeps that behavior while satisfying the submit gate.
        prompt_text = f"Category: {category}\n\n{text}"
        context = self._build_context(text, session_id, category=Category(name=category), action=action_obj)
        trace_id = generate_session_id().replace("-", "") if self.langfuse_client is not None else None
        ANSWER_RUNS_IN_PROGRESS.inc()
        started_at = perf_counter()
        outcome = "success"
        try:
            await self.answer_graph.ainvoke(
                {"messages": [HumanMessage(content=prompt_text)]},
                config=with_recursion_limit(self._build_config(session_id, trace_id=trace_id), self.settings),
                context=context,
            )
            payload = context.submitted_answer
            if payload is None:
                raise AnswerError("The agent loop finished without an answer payload", retryable=True)
            return AnswerResult(response=payload, trace_id=trace_id)
        except AppError:
            outcome = "error"
            raise
        except Exception as e:
            outcome = "error"
            logger.error("Answer run failed.", exc_info=True)
            raise AnswerError("Answer run failed", retryable=True) from e
        finally:
            ANSWER_RUN_DURATION_SECONDS.labels(outcome=outcome).observe(perf_counter() - started_at)
            ANSWER_RUNS_IN_PROGRESS.dec()

    def get_prompt_versions(self) -> dict[str, int | None]:
        """Return a dictionary mapping prompt names to their Langfuse version numbers.

        Combines the routing prompt versions from the assembler with the answer-side
        prompt versions, replacing the legacy triage and answer service reporting.

        Returns:
            dict[str, int | None]: Prompt name to version (or None when the prompt
            does not come from Langfuse); served by `/api/v1/prompt_versions`.
        """
        versions: dict[str, int | None] = dict(self.routing_prompts.prompt_versions)
        if self.settings.answer.agent_prompt.type == "langfuse":
            versions["agent"] = self.agent_prompt_version
        if self.settings.answer.format_prompt.type == "langfuse":
            versions["format"] = self.format_prompt_version
        if self.judge_handler is not None and self.settings.answer.judge.prompt.type == "langfuse":
            versions["judge"] = self.judge_prompt_version
        return versions

    async def cleanup(self) -> None:
        """Release resources held by the facade (retrieval clients).

        Closes the Qdrant KB client and, when configured, the DLF client. The
        guardrail service, preparser, and Zammad client are shared with the usecase
        runtime and cleaned up by its owner.
        """
        first_error: Exception | None = None
        try:
            await self.qdrant_kb_client.close()
        except Exception as e:
            first_error = e
            logger.error("Failed to close the Qdrant KB client during agent service cleanup", exc_info=True)
        if self.dlf_client is not None:
            try:
                await self.dlf_client.close()
            except Exception as e:
                if first_error is None:
                    first_error = e
                logger.error("Failed to close the DLF client during agent service cleanup", exc_info=True)
        if first_error is not None:
            raise first_error

    def _build_config(self, session_id: str | None, *, trace_id: str | None = None) -> RunnableConfig:
        """Build the runnable config for a graph invocation, with Langfuse callbacks when enabled.

        Parameters:
            session_id (str | None): Langfuse session id for the run.

        Returns:
            RunnableConfig: The base config for the graph invocation.
        """
        if self.langfuse_client is None:
            return RunnableConfig()
        return self.langfuse_client.build_config(session_id=session_id, trace_id=trace_id)

    def _build_context(
        self,
        user_text: str,
        session_id: str,
        *,
        category: Category | None = None,
        action: Action | None = None,
    ) -> AgentContext:
        """Build the run context with the facade's retrieval clients and prepared input.

        Parameters:
            user_text (str): The prepared ticket message the loop operates on.
            session_id (str): The run's Langfuse session id.
            category (Category | None): Pre-resolved category for answer mode; None in
                ticket and triage mode, where `route_request` resolves it.
            action (Action | None): Pre-resolved action for answer mode; None otherwise.

        Returns:
            AgentContext: The context for one graph invocation.
        """
        return AgentContext(
            qdrant_kb_client=self.qdrant_kb_client,
            dlf_client=self.dlf_client,
            user_text=user_text,
            session_id=session_id,
            category=category,
            action=action,
        )

    def _build_loop(
        self, tools: list[BaseTool], law_ids_by_tool_name: dict[str, str], *, include_knowledgebase: bool = True
    ) -> Any:
        """Build the agent loop for one mode with the unified middleware stack.

        Parameters:
            tools (list[BaseTool]): Tools available to the loop for this mode.
            law_ids_by_tool_name (dict[str, str]): Mapping from law tool names to law
                ids, used to allow re-retrieval of laws whose tool results were trimmed.

        Returns:
            Any: The compiled agent loop for the `agent_loop` node.
        """
        return build_agent_loop(
            model=self.answer_chat_model,
            system_prompt=self.agent_prompt,
            tools=tools,
            query_model=self.answer_chat_model,
            context_window_tokens=self.settings.genai.context_window_tokens,
            reserved_output_tokens=self.settings.genai.max_tokens,
            overhead_tokens=self.settings.genai.context_overhead_tokens,
            chars_per_token=self.settings.genai.chars_per_token,
            law_ids_by_tool_name=law_ids_by_tool_name,
            max_agent_turns=self.settings.pipeline.max_agent_turns,
            include_knowledgebase=include_knowledgebase,
        )

    async def _format_answer(self, candidate: AnswerCandidate, *, session_id: str | None = None) -> AnswerCandidate:
        """Format the drafted answer through the format chain.

        Parameters:
            candidate (AnswerCandidate): Draft answer whose response and subject are reformatted.
            session_id (str | None): Session id propagated to Langfuse.

        Returns:
            AnswerCandidate: The formatted answer payload.
        """
        return await format_answer(
            self.format_chat_model,
            candidate,
            self.langfuse_client,
            self.format_prompt,
            self.format_langfuse_prompt,
            session_id=session_id,
            tags=self.langfuse_tags,
        )

    def _resolve_prompt(
        self,
        prompt_config: PromptSourceConfig,
        prompt_source_name: str,
    ) -> tuple[str, int | None, PromptClient | None]:
        """Resolve a prompt from settings, a file, or Langfuse.

        Langfuse sources require enabled Langfuse settings, fetch failures map to a
        retryable `AnswerError`, and templates with Jinja2 syntax are rendered with
        the merged answer and judge contexts.

        Parameters:
            prompt_config (PromptSourceConfig): The configured prompt source.
            prompt_source_name (str): Human-readable source name used in errors.

        Returns:
            tuple[str, int | None, PromptClient | None]: The prompt text, its Langfuse
            version (or None), and the Langfuse prompt reference (or None).

        Raises:
            AnswerError: If a Langfuse prompt source cannot be fetched.
            ValueError: If the prompt source type is unsupported.
        """
        try:
            resolved = resolve_prompt_config(prompt_config, langfuse_client=self.langfuse_client)
        except LangfuseError as e:
            logger.error(f"Failed to resolve {prompt_source_name} from Langfuse.", exc_info=True)
            raise AnswerError(f"Failed to resolve {prompt_source_name} from Langfuse", retryable=True) from e
        template_content: str = resolved.content

        renderer = get_template_renderer()
        if renderer._has_jinja2_syntax(template_content):
            # Provide both answer and judge contexts so templates can access
            # shared runtime variables such as 'repair_enabled' and 'max_repairs'.
            context = merge_contexts(build_answer_context(self.settings.answer), build_judge_context(self.settings))
            return renderer.render_template(template_content, context), resolved.version, resolved.langfuse_prompt
        return template_content, resolved.version, resolved.langfuse_prompt

    def _triage_result_from_context(self, context: AgentContext, user_text: str, session_id: str) -> TriageResult:
        """Build the triage result from the routing outcome the loop stored in the context.

        Parameters:
            context (AgentContext): The run's agent context holding the routing outcome.
            user_text (str): The prepared message the loop operated on.
            session_id (str): The run's Langfuse session id.

        Returns:
            TriageResult: The resolved category, action, reasoning, confidence, and
            extracted values.

        A loop that ends without routing maps to the same graceful no-category,
        no-action outcome used for other deterministic agent failures.
        """
        categorization = context.categorization
        if categorization is None or context.action is None:
            return TriageResult(
                user_text=user_text,
                session_id=session_id,
                category=self.no_category,
                action=self.no_action,
                reasoning=MISSING_ROUTING_REASONING,
                confidence=1.0,
                extracted_values=None,
            )
        return TriageResult(
            user_text=user_text,
            session_id=session_id,
            category=categorization.category if categorization.category else self.no_category,
            action=context.action,
            reasoning=categorization.reasoning,
            confidence=categorization.confidence,
            extracted_values=categorization.extracted_values,
        )

    def _blocked_pipeline_result(
        self,
        context: AgentContext,
        user_text: str,
        session_id: str,
        exc: GuardrailBlockedError,
        *,
        trace_id: str | None = None,
    ) -> PipelineResult:
        """Map a guardrail block to the legacy no-answer outcome.

        Legacy performed two input evaluations: `predict_category` fell back to the
        no-category triage on a blocked input, and `ActionService.get_answer` raised
        `GuardrailBlockedError` on its own input check, which `execute_action` caught
        to post the no-answer internal note. With the single entry evaluation this
        facade performs that mapping: a block before routing yields the no-category
        fallback triage, a block after routing keeps the routed triage, and both
        return a `NoAnswerPossible` payload so `execute_action` posts the no-answer
        note through its regular no-answer branch.

        Parameters:
            context (AgentContext): The run's agent context; its routing outcome tells
                whether the block happened before or after routing.
            user_text (str): The prepared message the loop operated on.
            session_id (str): The run's Langfuse session id.
            exc (GuardrailBlockedError): The block raised by a guardrail node.

        Returns:
            PipelineResult: The legacy-shaped no-answer outcome for the run.
        """
        del exc
        categorization = context.categorization
        if categorization is not None and context.action is not None:
            triage_result: TriageResult = self._triage_result_from_context(context, user_text, session_id)
        else:
            triage_result = TriageResult(
                user_text=user_text,
                session_id=session_id,
                category=self.no_category,
                action=self.no_action,
                reasoning="Guardrails blocked the input, so no categorization was performed.",
                confidence=1.0,
                extracted_values=None,
            )
        logger.warning("Guardrails blocked ticket processing; returning the no-answer outcome.")
        return PipelineResult(
            triage=triage_result,
            answer=AnswerResult(response=NoAnswerPossible(reasoning=BLOCKED_ANSWER_REASONING), trace_id=trace_id),
        )

    @staticmethod
    def _build_genai_prompts(settings: ZammadAISettings) -> dict[str, str]:
        """Render the GenAI handler system prompts exactly like the legacy triage setup.

        Parameters:
            settings (ZammadAISettings): Configuration providing the triage categories
                and the answer/judge values used by the Jinja2 rendering context.

        Returns:
            dict[str, str]: The rendered `triage`, `days_since_request`, and
            `processing_id` system prompts.
        """
        prompts_dir = get_prompts_dir()
        renderer = get_template_renderer([prompts_dir])
        triage = settings.triage
        assert triage is not None
        context: dict[str, object] = {
            **build_triage_context(settings, triage.categories),
            **build_judge_context(settings),
        }
        return {
            "triage": renderer.render_template(load_prompt(prompts_dir / "triage" / "triage.prompt.md"), context),
            "days_since_request": renderer.render_template(
                load_prompt(prompts_dir / "triage" / "days_since_request.prompt.md"), context
            ),
            "processing_id": renderer.render_template(
                load_prompt(prompts_dir / "triage" / "processing_id.prompt.md"), context
            ),
        }
