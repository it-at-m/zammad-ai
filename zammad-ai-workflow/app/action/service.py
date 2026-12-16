"""Action service for executing post-triage ticket handling."""

from logging import Logger

from langfuse import propagate_attributes

from app.errors import ActionExecutionError, AppError
from app.guardrails import GuardrailService
from app.metrics import record_kafka_ticket_outcome
from app.models.answer import AnswerCandidate, AnswerResult, NoAnswerPossible, StaticAnswer
from app.models.triage import TriageResult
from app.observe.langfuse import LangfuseClient
from app.settings.settings import ZammadAISettings
from app.settings.triage import ActionTypes
from app.settings.zammad import ZammadAPISettings, ZammadEAISettings
from app.utils.logging import getLogger
from app.utils.token import compute_feedback_token
from app.zammad.api import ZammadAPIClient
from app.zammad.base import BaseZammadClient
from app.zammad.eai import ZammadEAIClient
from app.zammad.markers import NO_ANSWER_NOTE_SUBJECT
from app.zammad.processing import TicketProcessingState, ensure_ticket_not_already_processed


class ActionService:
    """Execute ticket actions based on triage category and action type."""

    logger: Logger = getLogger("zammad-ai.action.service")

    def __init__(
        self,
        settings: ZammadAISettings,
        guardrail_service: GuardrailService,
        langfuse_client: LangfuseClient | None = None,
        zammad_client: BaseZammadClient | None = None,
    ) -> None:
        """Initialize action execution with settings, guardrail service, Langfuse client, and Zammad client.

        The guardrail service and Langfuse client are shared with the usecase runtime
        and not owned: cleanup closes only a Zammad client this service created itself.
        """
        self.settings: ZammadAISettings = settings
        self.langfuse_client: LangfuseClient | None = langfuse_client
        self.guardrail_service: GuardrailService = guardrail_service
        self.max_user_text_length: int = settings.max_user_text_length
        # Zammad client setup
        if zammad_client is not None:
            self.zammad_client: BaseZammadClient = zammad_client
            self._owns_zammad_client = False
        elif isinstance(self.settings.zammad, ZammadAPISettings):
            self.zammad_client = ZammadAPIClient(settings=self.settings.zammad)
            self._owns_zammad_client = True
        elif isinstance(self.settings.zammad, ZammadEAISettings):
            self.zammad_client = ZammadEAIClient(settings=self.settings.zammad)
            self._owns_zammad_client = True
        else:
            raise ActionExecutionError("Invalid type for Zammad settings in configuration", retryable=False)

    async def execute_action(
        self,
        ticket_id: int,
        triage: TriageResult,
        answer_result: AnswerResult,
        session_id: str | None = None,
        original_group_id: int | None = None,
        original_group_name: str | None = None,
        allow_in_ai_group: bool = False,
        allow_no_answer_internal_note: bool = False,
    ) -> None:
        """Run the configured action for a ticket and publish or draft the answer.

        Parameters:
            ticket_id (int): ID of the ticket to execute the action for.
            triage (TriageResult): The triage result holding the resolved category and action.
            answer_result (AnswerResult): Pre-computed answer from the agentic pipeline.
                The payload and trace id are used as-is and the response guardrails are
                not evaluated again, because the pipeline already evaluated them.
            session_id (str | None): Langfuse session id used for the run.
            original_group_id (int | None): Original group id to restore on retries.
            original_group_name (str | None): Original group name to restore on retries.
            allow_in_ai_group (bool): Whether tickets already in the AI group may be processed.
            allow_no_answer_internal_note (bool): Whether a retry may proceed despite an existing no-answer internal note.
        """
        effective_session_id: str | None = session_id or triage.session_id
        try:
            category: str = triage.category.name
            action: str = triage.action.name
            reason: str = triage.reasoning
            feedback_trace_id: str | None = None

            if original_group_id is None:
                await self._ensure_ticket_not_already_processed(
                    ticket_id,
                    allow_no_answer_internal_note=allow_no_answer_internal_note,
                    allow_in_ai_group=allow_in_ai_group,
                )
            else:
                await self._ensure_ticket_not_already_processed(
                    ticket_id,
                    allow_no_answer_internal_note=allow_no_answer_internal_note,
                    original_group_id=original_group_id,
                    original_group_name=original_group_name,
                    allow_in_ai_group=allow_in_ai_group,
                )

            # The agentic pipeline already generated and guardrail-checked the answer.
            response = answer_result.response
            feedback_trace_id = answer_result.trace_id

            if isinstance(response, NoAnswerPossible):
                self.logger.info(f"No answer generated for ticket {ticket_id} with category {category}")
                if original_group_id is None:
                    await self._post_no_action_internal_note(
                        ticket_id=ticket_id,
                        category=category,
                        action=action,
                        reason=f"{reason}\n\nNo answer possible. Explanation:\n{response.reasoning}",
                        allow_in_ai_group=allow_in_ai_group,
                        allow_no_answer_internal_note=allow_no_answer_internal_note,
                    )
                else:
                    await self._post_no_action_internal_note(
                        ticket_id=ticket_id,
                        category=category,
                        action=action,
                        reason=f"{reason}\n\nNo answer possible. Explanation:\n{response.reasoning}",
                        original_group_id=original_group_id,
                        original_group_name=original_group_name,
                        allow_in_ai_group=allow_in_ai_group,
                        allow_no_answer_internal_note=allow_no_answer_internal_note,
                    )
                if self.settings.frontend.feedback.post_internal_note:
                    feedback_trace_id = self._create_feedback_trace(
                        user_text=triage.user_text[: self.max_user_text_length],
                        response=response,
                        session_id=effective_session_id,
                    )
                    if original_group_id is None:
                        await self._post_feedback_internal_note(
                            ticket_id=ticket_id,
                            user_text=triage.user_text[: self.max_user_text_length],
                            response=response,
                            trace_id=feedback_trace_id,
                            allow_in_ai_group=allow_in_ai_group,
                            allow_no_answer_internal_note=allow_no_answer_internal_note,
                        )
                    else:
                        await self._post_feedback_internal_note(
                            ticket_id=ticket_id,
                            user_text=triage.user_text[: self.max_user_text_length],
                            response=response,
                            trace_id=feedback_trace_id,
                            original_group_id=original_group_id,
                            original_group_name=original_group_name,
                            allow_in_ai_group=allow_in_ai_group,
                            allow_no_answer_internal_note=allow_no_answer_internal_note,
                        )
                record_kafka_ticket_outcome(
                    category=category,
                    action_type=triage.action.type,
                    outcome="manual",
                    usecase=self.settings.usecase.name,
                )
            elif triage.action.type == ActionTypes.NoAction:
                record_kafka_ticket_outcome(
                    category=category,
                    action_type=triage.action.type,
                    outcome="manual",
                    usecase=self.settings.usecase.name,
                )
            elif triage.category.auto_publish and (
                isinstance(response, StaticAnswer) or (isinstance(response, AnswerCandidate) and response.auto_publish)
            ):
                if original_group_id is None:
                    await self._ensure_ticket_not_already_processed(
                        ticket_id,
                        allow_no_answer_internal_note=allow_no_answer_internal_note,
                        allow_in_ai_group=allow_in_ai_group,
                    )
                else:
                    await self._ensure_ticket_not_already_processed(
                        ticket_id,
                        allow_no_answer_internal_note=allow_no_answer_internal_note,
                        original_group_id=original_group_id,
                        original_group_name=original_group_name,
                        allow_in_ai_group=allow_in_ai_group,
                    )
                await self.zammad_client.post_answer(
                    ticket_id=ticket_id,
                    text=response.response,
                    subject=response.subject if isinstance(response, AnswerCandidate) else "Answer",
                    internal=False,
                )
                record_kafka_ticket_outcome(
                    category=triage.category.name,
                    action_type=triage.action.type,
                    outcome="answer",
                    usecase=self.settings.usecase.name,
                )
                self.logger.info(f"Posted answer for ticket {ticket_id} with category {category}")
                # Optionally schedule the ticket to be moved to a pending-close state after configured days
                try:
                    pending_days: int | None = self.settings.zammad.pending_close_after_days
                    if pending_days is not None:
                        await self.zammad_client.set_ticket_pending_close(ticket_id=ticket_id, days=pending_days)
                        self.logger.info(
                            f"Scheduled ticket {ticket_id} to be set to pending close after {pending_days} days"
                        )
                except Exception:
                    # Don't fail the action execution if scheduling fails — just log
                    self.logger.error("Failed to schedule pending-close update for ticket.", exc_info=True)
                if self.settings.frontend.feedback.post_internal_note:
                    if isinstance(response, StaticAnswer):
                        feedback_trace_id = self._create_feedback_trace(
                            user_text=triage.user_text[: self.max_user_text_length],
                            response=response,
                            session_id=effective_session_id,
                        )
                    try:
                        if original_group_id is None:
                            await self._post_feedback_internal_note(
                                ticket_id=ticket_id,
                                user_text=triage.user_text[: self.max_user_text_length],
                                response=response,
                                trace_id=feedback_trace_id,
                                allow_in_ai_group=allow_in_ai_group,
                                allow_no_answer_internal_note=allow_no_answer_internal_note,
                                allow_ai_public_note=True,
                                published=True,
                            )
                        else:
                            await self._post_feedback_internal_note(
                                ticket_id=ticket_id,
                                user_text=triage.user_text[: self.max_user_text_length],
                                response=response,
                                trace_id=feedback_trace_id,
                                original_group_id=original_group_id,
                                original_group_name=original_group_name,
                                allow_in_ai_group=allow_in_ai_group,
                                allow_no_answer_internal_note=allow_no_answer_internal_note,
                                allow_ai_public_note=True,
                                published=True,
                            )
                    except Exception:
                        # Don't fail the action execution if the feedback note fails — just log
                        self.logger.error("Failed to post feedback note for published answer.", exc_info=True)
            else:
                if original_group_id is None:
                    await self._ensure_ticket_not_already_processed(
                        ticket_id,
                        allow_no_answer_internal_note=allow_no_answer_internal_note,
                        allow_in_ai_group=allow_in_ai_group,
                    )
                else:
                    await self._ensure_ticket_not_already_processed(
                        ticket_id,
                        allow_no_answer_internal_note=allow_no_answer_internal_note,
                        original_group_id=original_group_id,
                        original_group_name=original_group_name,
                        allow_in_ai_group=allow_in_ai_group,
                    )
                await self.zammad_client.post_shared_draft(
                    ticket_id=ticket_id,
                    text=response.response,
                )
                record_kafka_ticket_outcome(
                    category=triage.category.name,
                    action_type=triage.action.type,
                    outcome="shared_draft",
                    usecase=self.settings.usecase.name,
                )
                self.logger.info(f"Posted shared draft for ticket {ticket_id} with category {category}")
                if self.settings.frontend.feedback.post_internal_note and isinstance(
                    response, (AnswerCandidate, StaticAnswer)
                ):
                    if isinstance(response, StaticAnswer):
                        feedback_trace_id = self._create_feedback_trace(
                            user_text=triage.user_text[: self.max_user_text_length],
                            response=response,
                            session_id=effective_session_id,
                        )
                    if original_group_id is None:
                        await self._post_feedback_internal_note(
                            ticket_id=ticket_id,
                            user_text=triage.user_text[: self.max_user_text_length],
                            response=response,
                            trace_id=feedback_trace_id,
                            allow_in_ai_group=allow_in_ai_group,
                            allow_no_answer_internal_note=allow_no_answer_internal_note,
                        )
                    else:
                        await self._post_feedback_internal_note(
                            ticket_id=ticket_id,
                            user_text=triage.user_text[: self.max_user_text_length],
                            response=response,
                            trace_id=feedback_trace_id,
                            original_group_id=original_group_id,
                            original_group_name=original_group_name,
                            allow_in_ai_group=allow_in_ai_group,
                            allow_no_answer_internal_note=allow_no_answer_internal_note,
                        )
        except AppError:
            raise
        except Exception as e:
            self.logger.error("Action execution failed.", exc_info=True)
            raise ActionExecutionError("Action execution failed", retryable=True) from e

    async def _post_no_action_internal_note(
        self,
        ticket_id: int,
        category: str,
        action: str,
        reason: str,
        original_group_id: int | None = None,
        original_group_name: str | None = None,
        allow_in_ai_group: bool = False,
        allow_no_answer_internal_note: bool = False,
    ) -> None:
        assert self.settings.triage is not None
        if not self.settings.triage.no_action_internal_note:
            return
        state: TicketProcessingState | None = await self._ensure_ticket_not_already_processed(
            ticket_id,
            allow_no_answer_internal_note=allow_no_answer_internal_note,
            original_group_id=original_group_id,
            original_group_name=original_group_name,
            allow_in_ai_group=allow_in_ai_group,
        )
        if state is not None and state.has_no_answer_internal_note:
            self.logger.info(f"No-answer internal note already present for ticket {ticket_id}; skipping duplicate note")
            return
        text: str = _safe_format(
            template=self.settings.triage.no_action_internal_note,
            category=category,
            action=action,
            reason=reason,
        )
        await self.zammad_client.post_answer(
            ticket_id=ticket_id,
            text=text,
            subject=NO_ANSWER_NOTE_SUBJECT,
            internal=True,
        )
        self.logger.info(f"Posted internal note for ticket {ticket_id} with category {category}")

    def _create_feedback_trace(
        self, user_text: str, response: StaticAnswer | NoAnswerPossible, session_id: str | None = None
    ) -> str | None:
        if self.langfuse_client is None:
            return None

        self.langfuse_client.langfuse_handler.last_trace_id = None
        try:
            trace_name = "static-answer" if isinstance(response, StaticAnswer) else "no-answer"
            output_text = response.response if isinstance(response, StaticAnswer) else ""
            with propagate_attributes(session_id=session_id, tags=[self.settings.usecase.name]):
                with getattr(self.langfuse_client.langfuse, "start_as_current_observation")(
                    as_type="span", name=trace_name, input=user_text
                ) as observation:
                    observation.update(output=output_text)
                    self.langfuse_client.langfuse_handler.last_trace_id = observation.trace_id
                    return observation.trace_id
        except Exception:
            self.logger.error("Failed to create Langfuse trace for feedback note.", exc_info=True)
        return None

    async def _post_feedback_internal_note(
        self,
        ticket_id: int,
        user_text: str,
        response: AnswerCandidate | StaticAnswer | NoAnswerPossible,
        trace_id: str | None = None,
        original_group_id: int | None = None,
        original_group_name: str | None = None,
        allow_in_ai_group: bool = False,
        allow_no_answer_internal_note: bool = False,
        allow_ai_public_note: bool = False,
        published: bool = False,
    ) -> None:
        await self._ensure_ticket_not_already_processed(
            ticket_id,
            allow_no_answer_internal_note=allow_no_answer_internal_note or isinstance(response, NoAnswerPossible),
            original_group_id=original_group_id,
            original_group_name=original_group_name,
            allow_in_ai_group=allow_in_ai_group,
            allow_ai_public_note=allow_ai_public_note,
        )
        if trace_id and self.settings.frontend.base_url:
            # Generate a per-link token using the trace IO and the configured salt
            note_title = "Feedback zum KI-Antwortvorschlag"
            link_text = "Feedback zu Shared Draft geben"
            input: str = user_text or ""
            output: str
            if isinstance(response, AnswerCandidate):
                subject: str = response.subject if response.subject else ""
                output = subject + "\n\n" + response.response
                if published:
                    note_title = "Feedback zur KI-Antwort"
                    link_text = "Feedback zur KI-Antwort geben"
                else:
                    note_title = "Feedback zum KI-Antwortvorschlag"
                    link_text = "Feedback zu Shared Draft geben"
            elif isinstance(response, StaticAnswer):
                output = response.response
                note_title = "Feedback zur statischen Antwort"
                link_text = "Feedback zu Static Answer geben"
            else:
                output = ""
                note_title = "Feedback zur No-Answer"
                link_text = "Feedback zu No-Answer geben"

            try:
                output = output.replace("<br>", "\n").strip()
                token_output = output if output else trace_id
                salt: str = (
                    self.settings.frontend.feedback.salt.get_secret_value()
                    if self.settings.frontend.feedback.salt
                    else ""
                )
                token = compute_feedback_token(inp=input, out=token_output, salt=salt)
            except Exception:
                token = ""

            text = (
                f"<a href='{self.settings.frontend.base_url}/feedback/?trace_id={trace_id}&key={token}' target='_blank'>"
                f"{link_text}</a> (öffnet ein neues Fenster)"
            )
            await self.zammad_client.post_answer(
                ticket_id=ticket_id,
                text=text,
                subject=note_title,
                internal=True,  # Post an internal note to document that feedback can be given for the answer suggestion
            )

    async def _ensure_ticket_not_already_processed(
        self,
        ticket_id: int,
        *,
        allow_no_answer_internal_note: bool = False,
        original_group_id: int | None = None,
        original_group_name: str | None = None,
        allow_in_ai_group: bool = False,
        allow_ai_public_note: bool = False,
    ) -> TicketProcessingState | None:
        if not self.settings.zammad.duplicate_detection_enabled:
            return None

        ticket = await self.zammad_client.get_ticket(id=ticket_id)
        if (
            self.settings.zammad.type == "eai"
            and self.settings.zammad.ai_ticket_group_id is not None
            and original_group_id is not None
            and ticket.group_id == self.settings.zammad.ai_ticket_group_id
            and original_group_id != self.settings.zammad.ai_ticket_group_id
        ):
            ticket = ticket.model_copy(update={"group_id": original_group_id, "group_name": original_group_name})
        return ensure_ticket_not_already_processed(
            ticket,
            ai_group_id=self.settings.zammad.ai_ticket_group_id,
            ai_group_name=self.settings.zammad.ai_ticket_group_name,
            ai_ticket_author=self.settings.zammad.ai_ticket_author,
            duplicate_detection_enabled=self.settings.zammad.duplicate_detection_enabled,
            allow_no_answer_internal_note=allow_no_answer_internal_note,
            allow_in_ai_group=allow_in_ai_group,
            allow_ai_public_note=allow_ai_public_note,
        )

    async def cleanup(self) -> None:
        """Close the Zammad client when this service created it.

        The guardrail service and Langfuse client are shared with the usecase runtime
        and cleaned up by their owner.
        """
        if not self._owns_zammad_client:
            return
        try:
            await self.zammad_client.close()
        except Exception:
            self.logger.error("Failed to close Zammad client during action cleanup", exc_info=True)
            raise


class _SafeFormatDict(dict[str, str]):
    def __missing__(self, key: str) -> str:
        return f"{{{key}}}"


def _safe_format(template: str, **values: str) -> str:
    return template.format_map(_SafeFormatDict(values))
