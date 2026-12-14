"""Agent service facade contract (stub).

Single entry point that will replace the dissolved orchestration —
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
- `GuardrailBlockedError`: input blocked at the guardrails entry node or generated
  response blocked at the response guardrails node; not retryable; must propagate so
  the ActionService blocked-answer note handling stays unchanged (it is caught by
  ActionService and never reaches `classify_exception`).
- `AnswerServiceError`: answer loop failures; retryable, so it maps to NACK_RETRY.

Unexpected non-AppError exceptions are wrapped into typed AppErrors by the
implementation, exactly as the dissolved services do today.
"""

from dataclasses import dataclass

from app.guardrails import GuardrailService
from app.models.answer import AnswerResult
from app.models.triage import TriageResult
from app.models.zammad import ZammadTicket
from app.preparser.service import PreparserService
from app.settings import ZammadAISettings
from app.zammad.base import BaseZammadClient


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
        mirroring the existing service construction patterns. The exact set of
        internally created clients is finalized when the graph is assembled.

        Parameters:
            settings (ZammadAISettings): Configuration for the usecase this facade serves.
            guardrail_service (GuardrailService | None): Guardrail service for the entry
                and response guardrail nodes; created from settings when None.
            preparser_service (PreparserService | None): Preparser applied to the ticket
                message on the entry path; created from settings when None.
            zammad_client (BaseZammadClient | None): Zammad client for attachment
                fetching on the entry path; created from settings when None.

        Raises:
            NotImplementedError: Stub only; implemented with the graph assembly.
        """
        raise NotImplementedError("Stub only — implemented by the graph assembly and facade integration.")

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
            TriageError: Routing failed (GenAI, Zammad, guardrail evaluation); the
                retryable flag is preserved.
            GuardrailBlockedError: Input or generated response blocked by guardrails.
            AnswerServiceError: The answer loop failed; retryable.
        """
        raise NotImplementedError("Stub only — implemented by the graph assembly and facade integration.")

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
            TriageError: Routing failed (GenAI, guardrail evaluation); the retryable
                flag is preserved.
        """
        raise NotImplementedError("Stub only — implemented by the graph assembly and facade integration.")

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
            GuardrailBlockedError: Input or generated response blocked by guardrails.
            AnswerServiceError: The answer loop failed; retryable.
        """
        raise NotImplementedError("Stub only — implemented by the graph assembly and facade integration.")

    def get_prompt_versions(self) -> dict[str, int | None]:
        """Return a dictionary mapping prompt names to their Langfuse version numbers.

        Returns:
            dict[str, int | None]: Prompt name to version (or None when the prompt
            does not come from Langfuse); served by `/api/v1/prompt_versions`.
        """
        raise NotImplementedError("Stub only — implemented by the metrics wiring and lifecycle cleanup.")

    async def cleanup(self) -> None:
        """Release resources held by the facade (model clients, retrieval clients, guardrails).

        Raises:
            NotImplementedError: Stub only; implemented with metrics wiring and lifecycle cleanup.
        """
        raise NotImplementedError("Stub only — implemented by the metrics wiring and lifecycle cleanup.")
