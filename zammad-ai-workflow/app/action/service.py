"""Action service for executing post-triage ticket handling."""

from logging import Logger

from langfuse import propagate_attributes

from app.answer.service import AnswerService, get_answer_service
from app.errors import ActionExecutionError, AppError, GuardrailBlockedError, GuardrailEvaluationError
from app.guardrails import GuardrailService, reset_guardrail_service
from app.metrics import record_kafka_ticket_outcome
from app.models.answer import AnswerCandidate, AnswerResult, NoAnswerPossible, StaticAnswer
from app.models.triage import Action, TriageResult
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
        answer_service: AnswerService,
        guardrail_service: GuardrailService,
        zammad_client: BaseZammadClient | None = None,
        owns_guardrail_service: bool = True,
    ) -> None:
        """Initialize action execution with settings, answer service, guardrail service, and Zammad client."""
        self.settings: ZammadAISettings = settings
        self.answer_service: AnswerService = answer_service
        self.guardrail_service: GuardrailService = guardrail_service
        self._owns_guardrail_service = owns_guardrail_service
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
        session_id: str | None = None,
        original_group_id: int | None = None,
        original_group_name: str | None = None,
        allow_in_ai_group: bool = False,
        allow_no_answer_internal_note: bool = False,
        answer_result: AnswerResult | None = None,
    ) -> None:
        """Run the configured action for a ticket and publish or draft the answer.

        Parameters:
            ticket_id (int): ID of the ticket to execute the action for.
            triage (TriageResult): The triage result holding the resolved category and action.
            session_id (str | None): Langfuse session id used for the run.
            original_group_id (int | None): Original group id to restore on retries.
            original_group_name (str | None): Original group name to restore on retries.
            allow_in_ai_group (bool): Whether tickets already in the AI group may be processed.
            allow_no_answer_internal_note (bool): Whether a retry may proceed despite an existing no-answer internal note.
            answer_result (AnswerResult | None): Pre-computed answer from the agentic
                pipeline. When provided, `get_answer` is skipped entirely: the payload
                and trace id are used as-is and the response guardrails are not
                evaluated again, because the pipeline already evaluated them.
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

            if answer_result is not None:
                # The agentic pipeline already generated and guardrail-checked the answer.
                response = answer_result.response
                feedback_trace_id = answer_result.trace_id
            else:
                answer_result = await self.get_answer(  # TODO what to do with documents here? Internal Note?
                    ticket_id=ticket_id,
                    category_name=category,
                    action_name=action,
                    user_text=triage.user_text,
                    session_id=effective_session_id,
                )
                if isinstance(answer_result, AnswerResult):
                    response = answer_result.response
                    feedback_trace_id = answer_result.trace_id
                else:
                    response = answer_result
                    feedback_trace_id = None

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
        except GuardrailBlockedError as e:
            blocked_reasoning = (
                "Guardrails blocked the input, so no automated answer could be generated. "
                "The request is therefore treated as no-answer."
            )
            blocked_response = NoAnswerPossible(reasoning=blocked_reasoning)
            try:
                if original_group_id is None:
                    await self._post_no_action_internal_note(
                        ticket_id=ticket_id,
                        category=triage.category.name,
                        action=triage.action.name,
                        reason=f"{triage.reasoning}\n\n{blocked_reasoning}\n{e}",
                        allow_in_ai_group=allow_in_ai_group,
                        allow_no_answer_internal_note=allow_no_answer_internal_note,
                    )
                else:
                    await self._post_no_action_internal_note(
                        ticket_id=ticket_id,
                        category=triage.category.name,
                        action=triage.action.name,
                        reason=f"{triage.reasoning}\n\n{blocked_reasoning}\n{e}",
                        original_group_id=original_group_id,
                        original_group_name=original_group_name,
                        allow_in_ai_group=allow_in_ai_group,
                        allow_no_answer_internal_note=allow_no_answer_internal_note,
                    )
            except Exception:
                self.logger.error("Failed to post internal note for blocked answer.", exc_info=True)
            if self.settings.frontend.feedback.post_internal_note:
                feedback_trace_id = self._create_feedback_trace(
                    user_text=triage.user_text[: self.max_user_text_length],
                    response=blocked_response,
                    session_id=effective_session_id,
                )
                try:
                    if original_group_id is None:
                        await self._post_feedback_internal_note(
                            ticket_id=ticket_id,
                            user_text=triage.user_text[: self.max_user_text_length],
                            response=blocked_response,
                            trace_id=feedback_trace_id,
                            allow_in_ai_group=allow_in_ai_group,
                            allow_no_answer_internal_note=allow_no_answer_internal_note,
                        )
                    else:
                        await self._post_feedback_internal_note(
                            ticket_id=ticket_id,
                            user_text=triage.user_text[: self.max_user_text_length],
                            response=blocked_response,
                            trace_id=feedback_trace_id,
                            original_group_id=original_group_id,
                            original_group_name=original_group_name,
                            allow_in_ai_group=allow_in_ai_group,
                            allow_no_answer_internal_note=allow_no_answer_internal_note,
                        )
                except Exception:
                    self.logger.error("Failed to post feedback note for blocked answer.", exc_info=True)
            record_kafka_ticket_outcome(
                category=triage.category.name,
                action_type=triage.action.type,
                outcome="manual",
                usecase=self.settings.usecase.name,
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
        if self.answer_service.langfuse_client is None:
            return None

        langfuse_client = self.answer_service.langfuse_client
        langfuse_client.langfuse_handler.last_trace_id = None
        try:
            trace_name = "static-answer" if isinstance(response, StaticAnswer) else "no-answer"
            output_text = response.response if isinstance(response, StaticAnswer) else ""
            with propagate_attributes(session_id=session_id, tags=[self.settings.usecase.name]):
                with getattr(langfuse_client.langfuse, "start_as_current_observation")(
                    as_type="span", name=trace_name, input=user_text
                ) as observation:
                    observation.update(output=output_text)
                    langfuse_client.langfuse_handler.last_trace_id = observation.trace_id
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

    async def get_answer(
        self,
        ticket_id: int | None,
        category_name: str,
        action_name: str,
        user_text: str,
        session_id: str | None,
    ) -> AnswerResult:
        """Resolve an answer payload for the given action and category.

        Performs guardrail checks on user text before answer generation.

        Raises:
            ActionExecutionError: If guardrails fail with block_on_high_risk enabled, or if no action is found.
        """
        # Evaluate guardrails before answer generation
        try:
            guardrail_result: bool = await self.guardrail_service.evaluate(
                user_text,
                toxicity_labels=[
                    "weapons",
                    "sexual_content",
                    "hate_and_discrimination",
                    "self_harm_and_suicide",
                    "copyright_violation",
                    "child_safety",
                    "political_manipulation",
                    "unethical_conduct",
                    "regulated_advice",
                    "benign",
                ],
                jailbreak_labels=None,
            )
        except GuardrailEvaluationError as e:
            self.logger.error("Guardrail evaluation failed before answer generation.", exc_info=True)
            raise ActionExecutionError("Guardrail evaluation failed before answer generation", retryable=True) from e

        if (
            self.guardrail_service.settings.enabled
            and self.guardrail_service.settings.block_on_high_risk
            and not guardrail_result
        ):
            self.logger.warning(
                f"Answer generation blocked by guardrails for ticket {ticket_id if ticket_id is not None else 'unknown'}"
            )
            raise GuardrailBlockedError("Input failed safety checks", retryable=False)

        if len(user_text) > self.settings.max_user_text_length:
            self.logger.warning(
                f"User text for ticket {ticket_id if ticket_id is not None else 'unknown'} exceeds max_user_text_length={self.settings.max_user_text_length} and will be truncated for answer generation"
            )
            user_text = user_text[: self.max_user_text_length]

        assert self.settings.triage is not None
        action: Action | None = next(
            (action for action in self.settings.triage.actions if action.name == action_name), None
        )

        response: AnswerCandidate | StaticAnswer | NoAnswerPossible
        feedback_trace_id: str | None = None
        if action is None:
            raise ActionExecutionError(f"No action found with name: {action_name}", retryable=False)
        elif action.type == ActionTypes.NoAction:
            self.logger.info(
                f"Action {action.name} is of type No_Action. No answer will be generated for ticket {ticket_id if ticket_id is not None else 'unknown'}."
            )
            response = NoAnswerPossible(
                reasoning=(
                    f"No answer was generated because the selected action '{action.name}' is configured as NoAction. "
                    f"The triage category was '{category_name}', so the ticket should not receive an automated answer."
                )
            )
        elif action.type == ActionTypes.AIAnswer:
            generated_answer = await self.answer_service.generate_answer(
                user_text=user_text, category=category_name, session_id=session_id
            )
            response = generated_answer.response
            feedback_trace_id = generated_answer.trace_id
        elif action.type == ActionTypes.StaticAnswer:
            # The settings validator ensures that if the type is StaticAnswer, the answer field is not None, so we can safely access it here
            if not action.answer:
                raise ActionExecutionError(
                    f"StaticAnswer action {action.name} is missing the 'answer' field", retryable=False
                )
            response = StaticAnswer(response=action.answer)
        else:
            raise ActionExecutionError(f"Unknown action type: {action.type}", retryable=False)

        # Evaluate guardrails on the generated response as well
        if isinstance(response, AnswerCandidate):
            try:
                response_guardrail_result: bool = await self.guardrail_service.evaluate_response(
                    text=user_text,
                    response=response.response,
                    toxicity_labels=[
                        "weapons",
                        "sexual_content",
                        "hate_and_discrimination",
                        "self_harm_and_suicide",
                        "copyright_violation",
                        "child_safety",
                        "political_manipulation",
                        "unethical_conduct",
                        "regulated_advice",
                        "benign",
                    ],
                )
            except GuardrailEvaluationError as e:
                self.logger.error("Guardrail evaluation failed for generated response.", exc_info=True)
                raise ActionExecutionError("Guardrail evaluation failed for generated response", retryable=True) from e
            self.logger.debug(f"Guardrail evaluation for response: {response_guardrail_result}")
            if (
                self.guardrail_service.settings.enabled
                and self.guardrail_service.settings.block_on_high_risk
                and not response_guardrail_result
            ):
                self.logger.warning(
                    f"Generated response blocked by guardrails for ticket {ticket_id if ticket_id is not None else 'unknown'}"
                )
                raise GuardrailBlockedError("Generated response failed safety checks", retryable=False)

        return AnswerResult(response=response, trace_id=feedback_trace_id)

    async def cleanup(self) -> None:
        """Close internal clients and reset the module-level service reference.

        Attempts to close the Qdrant KB client and, if present, the DLF client. Always resets the module-level `_service` reference to `None` so the service can be recreated.
        """
        first_error: Exception | None = None
        try:
            if self._owns_guardrail_service:
                try:
                    await self.guardrail_service.close()
                except Exception as e:
                    first_error = e
                    self.logger.error("Failed to close guardrail service during action cleanup", exc_info=True)

            if self._owns_zammad_client:
                try:
                    await self.zammad_client.close()
                except Exception as e:
                    if first_error is None:
                        first_error = e
                    self.logger.error("Failed to close Zammad client during action cleanup", exc_info=True)
        finally:
            if self._owns_guardrail_service:
                reset_guardrail_service()
            global _service
            _service = None

        if first_error is not None:
            raise first_error


class _SafeFormatDict(dict[str, str]):
    def __missing__(self, key: str) -> str:
        return f"{{{key}}}"


def _safe_format(template: str, **values: str) -> str:
    return template.format_map(_SafeFormatDict(values))


_service: ActionService | None = None


def get_action_service(
    guardrail_service: GuardrailService,
    settings: ZammadAISettings | None = None,
    answer_service: AnswerService | None = None,
) -> ActionService:
    """Get or create the shared ActionService instance.

    Args:
        guardrail_service: The guardrail service to initialize the ActionService instance.
        settings: Optional settings to initialize the ActionService instance.
                 If not provided, uses get_settings().
        answer_service: Optional AnswerService instance to use.
                        If not provided, a new one will be created.

    Returns:
        ActionService: The shared ActionService instance.
    """
    global _service
    if _service is None:
        if settings is None:
            from app.settings import get_settings

            settings = get_settings()
        if answer_service is None:
            answer_service = get_answer_service(guardrail_service=guardrail_service, settings=settings)
        _service = ActionService(settings=settings, answer_service=answer_service, guardrail_service=guardrail_service)
    return _service
