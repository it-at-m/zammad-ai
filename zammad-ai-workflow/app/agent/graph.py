"""Graph assembly for the agentic pipeline: fixed nodes around the agent loop.

`build_agent_graph` composes the outer graph that wraps the model-decided loop
with deterministic nodes:

- `guardrails_input` evaluates the prepared user text once at entry (replacing the
  duplicated triage and answer input checks) and raises `GuardrailBlockedError`
  when the input is blocked, so the ActionService blocked-answer handling keeps
  working unchanged.
- `kb_seed` seeds the knowledge-base context once at entry through the injected
  builder (in production `build_kb_context` from `app.agent.context_middleware`), so
  the loop's knowledge-base middleware skips its own query generation.
- `agent_loop` is the `create_agent` loop built by `build_agent_loop`, embedded as
  a subgraph node; its submit gate, deterministic loop exit, and turn budget end
  the run independently of model behavior.
- `judge` evaluates the submitted answer and routes a repair message back into the
  loop while repairs are left, keeping the full conversation history; the
  deterministic outcomes (`NoAction`, `StaticAnswer`, turn budget exhaustion) are
  synthesized here without model involvement, mirroring the legacy
  `ActionService.get_answer` behavior.
- `format` renders the final answer text through the injected format chain and
  applies the legacy post-processing in the legacy order: asterisk sanitization,
  knowledge-base URL crafting, and the AI answer disclaimer.
- `guardrails_response` evaluates the final formatted answer, preserving the
  legacy order in which the guardrails see exactly the text that would be posted.

`build_triage_graph` reuses the same entry path (guardrails input and KB seed)
with a loop that only offers `route_request` and `submit_triage`, and ends the run
right after the loop because there is no answer payload to judge or format.

All node dependencies are injected, mirroring the `build_route_tool` seam pattern:
the graph module stays free of concrete client and prompt wiring, which is the
facade's job.
"""

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from logging import Logger
from typing import Annotated, Any, Literal, Protocol

from langchain.agents import create_agent
from langchain.messages import AnyMessage, HumanMessage, SystemMessage
from langchain.tools import BaseTool
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import get_runtime
from langgraph.types import Command
from typing_extensions import TypedDict

from app.agent.context import AgentContext
from app.agent.context_middleware import (
    KB_CONTEXT_EMPTY,
    KB_CONTEXT_HEADER,
    build_context_trimming_middleware,
    build_knowledgebase_middleware,
)
from app.agent.middleware import (
    build_loop_exit_middleware,
    build_submit_gate_middleware,
    build_turn_budget_middleware,
)
from app.errors import (
    ActionExecutionError,
    GuardrailBlockedError,
    GuardrailEvaluationError,
    TriageError,
)
from app.models.answer import AnswerCandidate, DocumentDict, JudgeResult, NoAnswerPossible, StaticAnswer
from app.settings.triage import Action, ActionTypes
from app.utils.logging import getLogger

logger: Logger = getLogger("zammad-ai.agent.graph")

GUARDRAIL_TOXICITY_LABELS: list[str] = [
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
]

TURN_BUDGET_EXHAUSTED_REASONING: str = (
    "No answer was generated because the agent turn budget was exhausted before the agent submitted a final answer."
)

MISSING_SUBMISSION_REASONING: str = (
    "No answer was generated because the agent ended the run without submitting a final answer, "
    "although turn budget was still available."
)

MISSING_ROUTING_REASONING: str = (
    "No answer was generated because the agent ended the run without resolving a category and action; "
    "the request could not be routed to a configured response workflow."
)

KBContextBuilder = Callable[[Any, BaseChatModel, Sequence[Any]], Awaitable[str]]
FormatAnswer = Callable[..., Awaitable[AnswerCandidate]]


class GuardrailEvaluator(Protocol):
    """Interface for guardrail evaluation used by the graph nodes.

    The production implementation is `app.guardrails.GuardrailService`; tests
    inject fakes.
    """

    settings: Any

    async def evaluate(
        self,
        text: str,
        toxicity_labels: list[str] | None = None,
        jailbreak_labels: list[str] | None = None,
    ) -> bool:
        """Evaluate user input text and return whether it is safe."""
        ...

    async def evaluate_response(
        self,
        text: str,
        response: str,
        toxicity_labels: list[str] | None = None,
    ) -> bool:
        """Evaluate a generated response and return whether it is safe."""
        ...


class AnswerJudge(Protocol):
    """Interface for judging a drafted answer.

    The production implementation is `app.answer.judge.JudgeHandler`; tests inject
    fakes.
    """

    async def judge_answer(
        self,
        question: str,
        answer: str,
        session_id: str | None = None,
    ) -> JudgeResult:
        """Judge an answer and return the structured result."""
        ...


class GraphNode(Protocol):
    """Callable graph node receiving the graph state.

    The protocol matches langgraph's node callables: the state parameter is
    accepted by name, and the call resolves to the state update, a routing
    command, or None.
    """

    async def __call__(self, state: AgentGraphState) -> Any: ...


class AgentGraphState(TypedDict):
    """State of the outer agent graph.

    The `messages` key is shared with the embedded loop subgraph, so the loop's
    conversation flows back into the outer state and a repair message appended by
    the judge node is visible to the re-entered loop.

    The remaining keys are observability echoes: the fixed nodes transport their
    results through the run's `AgentContext`, which a graph trace cannot see, so
    each node also mirrors a human-readable outcome into the state. Without them
    LangGraph records `None` as the node output and Langfuse shows the step as
    `undefined`.

    Attributes:
        messages (list[AnyMessage]): The conversation messages shared with the loop.
        repairs_used (int): Number of repair re-entries the judge node has issued.
        input_guardrails (str): Outcome of the entry guardrail evaluation.
        kb_seed (str): The seeded knowledge-base context, or a skip note.
        judge_outcome (str): Outcome of the judge node for this visit.
        formatted_answer (str): The formatted answer text, or a skip note.
        response_guardrails (str): Outcome of the response guardrail evaluation.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    repairs_used: int
    input_guardrails: str
    kb_seed: str
    judge_outcome: str
    formatted_answer: str
    response_guardrails: str


def build_agent_loop(
    *,
    model: BaseChatModel,
    system_prompt: str,
    tools: Sequence[BaseTool],
    query_model: BaseChatModel,
    context_window_tokens: int,
    reserved_output_tokens: int,
    overhead_tokens: int = 8192,
    chars_per_token: float = 3.0,
    law_ids_by_tool_name: Mapping[str, str] | None = None,
    max_agent_turns: int,
    include_knowledgebase: bool = True,
) -> Any:
    """Build the inner agent loop with the unified middleware stack.

    The loop carries the submit gate, the deterministic loop exit, the turn budget,
    the knowledge-base middleware (a no-op once the entry seed set the context), and
    the context-trimming middleware, in every mode; only the tool set differs
    between the ticket, triage, and answer modes.

    Parameters:
        model (BaseChatModel): The loop model deciding tool calls.
        system_prompt (str): System prompt of the loop.
        tools (Sequence[BaseTool]): Tools available to the loop for this mode.
        query_model (BaseChatModel): Model used by the knowledge-base middleware when
            the entry seed did not provide a context.
        context_window_tokens (int): Context window of the loop model in tokens.
        reserved_output_tokens (int): Tokens reserved for the model response (`max_tokens`).
        overhead_tokens (int): Reserve for the agent prompt, tools, and tokenization overhead.
        chars_per_token (float): Estimated characters per token for token-count approximation.
        law_ids_by_tool_name (Mapping[str, str] | None): Mapping from law tool names to law
            ids, used to allow re-retrieval of laws whose tool results were trimmed.
        max_agent_turns (int): Maximum number of model calls per run (`pipeline.max_agent_turns`).

    Returns:
        Any: The compiled agent loop (`create_agent` graph) to embed as the
        `agent_loop` node.
    """
    return create_agent(
        model=model,
        system_prompt=system_prompt,
        tools=list(tools),
        context_schema=AgentContext,
        middleware=[
            build_submit_gate_middleware(),
            build_loop_exit_middleware(),
            build_turn_budget_middleware(max_agent_turns),
            *([build_knowledgebase_middleware(query_model)] if include_knowledgebase else []),
            build_context_trimming_middleware(
                context_window_tokens=context_window_tokens,
                reserved_output_tokens=reserved_output_tokens,
                overhead_tokens=overhead_tokens,
                chars_per_token=chars_per_token,
                law_ids_by_tool_name=law_ids_by_tool_name,
            ),
        ],
    )


def build_guardrails_input_node(guardrail_service: GuardrailEvaluator) -> GraphNode:
    """Build the entry node that evaluates the input guardrails once per run.

    The node evaluates the prepared user text from the context. An evaluation
    failure raises a retryable `TriageError`; a blocked input raises
    `GuardrailBlockedError` so it propagates to the ActionService blocked-answer
    handling unchanged. Empty texts are skipped by the guardrail service itself,
    mirroring the legacy short-circuit.

    Parameters:
        guardrail_service (GuardrailEvaluator): The guardrail service to evaluate with.

    Returns:
        Callable[[AgentGraphState], Awaitable[Any]]: The `guardrails_input` node.
    """

    async def guardrails_input_node(state: AgentGraphState) -> dict[str, Any] | None:
        """Evaluate the input guardrails and raise on blocked or failed evaluation.

        Parameters:
            state (AgentGraphState): Current graph state (unused).

        Returns:
            dict[str, Any]: State update echoing the guardrail outcome, so the
            trace shows the step's output.

        Raises:
            TriageError: If the guardrail evaluation fails; retryable.
            GuardrailBlockedError: If the input is blocked by guardrails.
        """
        del state
        runtime = get_runtime(AgentContext)
        text: str = runtime.context.user_text or ""
        try:
            result: bool = await guardrail_service.evaluate(
                text,
                toxicity_labels=GUARDRAIL_TOXICITY_LABELS,
                jailbreak_labels=None,
            )
        except GuardrailEvaluationError as e:
            logger.error("Guardrail evaluation failed at the graph entry.", exc_info=True)
            raise TriageError("Guardrail evaluation failed at the graph entry", retryable=True) from e
        if guardrail_service.settings.enabled and guardrail_service.settings.block_on_high_risk and not result:
            logger.warning("Input blocked by guardrails at the graph entry.")
            raise GuardrailBlockedError("Input failed safety checks", retryable=False)
        outcome = "passed" if result else "not blocked: block_on_high_risk is disabled"
        return {"input_guardrails": outcome}

    return guardrails_input_node


def build_kb_seed_node(
    kb_context_builder: KBContextBuilder,
    query_model: BaseChatModel,
) -> GraphNode:
    """Build the node that seeds the knowledge-base context once at entry.

    The node calls the injected builder (in production `_build_kb_context`), stores
    the result in the context, and injects it as a system message, so the loop's
    knowledge-base middleware skips its own query generation. A failing seed falls
    back to the empty knowledge-base context instead of failing the run, mirroring
    the legacy middleware behavior.

    Parameters:
        kb_context_builder (KBContextBuilder): The knowledge-base context builder.
        query_model (BaseChatModel): Model passed through to the builder for query
            generation.

    Returns:
        Callable[[AgentGraphState], Awaitable[Any]]: The `kb_seed` node.
    """

    async def kb_seed_node(state: AgentGraphState) -> dict[str, Any] | None:
        """Seed the knowledge-base context and inject it as a system message.

        Parameters:
            state (AgentGraphState): Current graph state providing the conversation
                messages for the query generation.

        Returns:
            dict[str, Any]: Message update with the seeded context and the `kb_seed`
            echo for the trace; the echo alone when the context was already seeded.
        """
        runtime = get_runtime(AgentContext)
        context = runtime.context
        if context.action is not None and context.action.type in (ActionTypes.NoAction, ActionTypes.StaticAnswer):
            context.knowledgebase_context = KB_CONTEXT_HEADER + "\n\n" + KB_CONTEXT_EMPTY
            return {"kb_seed": "skipped: deterministic action does not require knowledge-base retrieval"}
        if context.knowledgebase_context:
            return {"kb_seed": "skipped: knowledge-base context already seeded"}
        try:
            built: str = await kb_context_builder(runtime, query_model, state.get("messages", []))
        except Exception:
            logger.error("Failed to build the knowledge-base context at the graph entry.", exc_info=True)
            built = KB_CONTEXT_HEADER + "\n\n" + KB_CONTEXT_EMPTY
        context.knowledgebase_context = built
        return {"messages": [SystemMessage(content=built)], "kb_seed": built}

    return kb_seed_node


def no_action_answer(action: Action, category_name: str) -> NoAnswerPossible:
    """Build the deterministic no-answer payload for a `NoAction` action.

    Parameters:
        action (Action): The resolved no-action.
        category_name (str): Name of the resolved category for the reasoning text.

    Returns:
        NoAnswerPossible: The deterministic no-answer payload with the legacy text.
    """
    return NoAnswerPossible(
        reasoning=(
            f"No answer was generated because the selected action '{action.name}' is configured as NoAction. "
            f"The triage category was '{category_name}', so the ticket should not receive an automated answer."
        )
    )


def _static_answer(action: Action) -> StaticAnswer:
    """Build the configured static answer payload.

    Parameters:
        action (Action): The resolved static-answer action carrying the configured text.

    Returns:
        StaticAnswer: The deterministic static answer payload.

    Raises:
        ActionExecutionError: If the static answer action misses its answer text.
    """
    if not action.answer:
        raise ActionExecutionError(
            f"StaticAnswer action {action.name} is missing the 'answer' field",
            retryable=False,
        )
    return StaticAnswer(response=action.answer)


def _unsubmitted_answer(context: AgentContext, max_agent_turns: int) -> NoAnswerPossible:
    """Build the no-answer payload for an `AIAnswer` run that ended without a submission.

    The run can reach the judge without a submitted payload either because the turn
    budget was exhausted or because the model ended its turn without calling a
    submit tool; the reasoning states the actual cause.

    Parameters:
        context (AgentContext): The run's agent context holding the turn counter.
        max_agent_turns (int): Maximum number of model calls per run
            (`pipeline.max_agent_turns`).

    Returns:
        NoAnswerPossible: The no-answer payload for the unsubmitted run.
    """
    if context.agent_turns >= max_agent_turns:
        return NoAnswerPossible(reasoning=TURN_BUDGET_EXHAUSTED_REASONING)
    return NoAnswerPossible(reasoning=MISSING_SUBMISSION_REASONING)


JudgeRoute = Literal["agent_loop", "format"]


def _judge_route(
    target: JudgeRoute,
    update: dict[str, Any] | None = None,
    outcome: str = "",
) -> Command[JudgeRoute]:
    """Build the routing command to the given judge successor node.

    Parameters:
        target (JudgeRoute): The node to route to (`agent_loop` for a repair
            re-entry, `format` to continue).
        update (dict[str, Any] | None): State update applied with the command.
        outcome (str): Human-readable judge outcome echoed into the state so the
            trace shows what the judge decided.

    Returns:
        Command[JudgeRoute]: The routing command.
    """
    return Command[JudgeRoute](goto=target, update={**(update or {}), "judge_outcome": outcome})


def build_judge_node(
    judge_handler: AnswerJudge | None,
    repair_prompt: str,
    max_repairs: int,
    max_agent_turns: int,
) -> GraphNode:
    """Build the judge node with the repair edge back into the loop.

    The configured deterministic actions are resolved first, mirroring the legacy
    `ActionService.get_answer`: a `NoAction` resolves to `NoAnswerPossible` and a
    `StaticAnswer` resolves to the configured static text without model
    involvement, ignoring any payload a concurrent submit may have stored. For an
    `AIAnswer` action the node judges the submitted `AnswerCandidate`: a passed
    judgment continues to the format node; a failed judgment with repairs left
    appends the formatted repair message to the conversation (keeping the full
    history), clears the submitted payload so the submit gate accepts a corrected
    submission, and routes back into the loop; a failed judgment with the repairs
    exhausted disables auto-publish and continues. An `AIAnswer` run without a
    submission maps to the `NoAnswerPossible` path, distinguishing an exhausted
    turn budget from a run the model ended without a submit call.

    Parameters:
        judge_handler (AnswerJudge | None): The judge to evaluate with; None skips
            judging and keeps the submitted payload unchanged.
        repair_prompt (str): Resolved repair prompt template formatted with the
            question, category, answer, judgment reasoning, and repair instructions.
        max_repairs (int): Maximum number of repair re-entries per run
            (`answer.judge.max_repairs`).
        max_agent_turns (int): Maximum number of model calls per run
            (`pipeline.max_agent_turns`), used to distinguish turn-budget
            exhaustion from a missing submission.

    Returns:
        GraphNode: The `judge` node.
    """

    async def judge_node(state: AgentGraphState) -> Command[JudgeRoute] | None:
        """Judge the submitted answer and route either back into the loop or to the format node.

        Parameters:
            state (AgentGraphState): Current graph state holding the repair counter.

        Returns:
            Command[JudgeRoute] | None: A command routing back into the loop for the
            next repair, or to the format node to continue.

        Raises:
            TriageError: If no action was resolved for the run.
            ActionExecutionError: If the action type is unknown.
        """
        runtime = get_runtime(AgentContext)
        context = runtime.context
        action = context.action
        if action is None:
            context.submitted_answer = NoAnswerPossible(reasoning=MISSING_ROUTING_REASONING)
            return _judge_route("format", outcome="no routing outcome; no-answer fallback generated")
        if action.type == ActionTypes.NoAction:
            category_name: str = context.category.name if context.category is not None else ""
            context.submitted_answer = no_action_answer(action, category_name)
            return _judge_route("format", outcome=f"resolved NoAction action '{action.name}'; no answer generated")
        if action.type == ActionTypes.StaticAnswer:
            context.submitted_answer = _static_answer(action)
            return _judge_route("format", outcome=f"resolved StaticAnswer action '{action.name}'")
        if action.type != ActionTypes.AIAnswer:
            raise ActionExecutionError(f"Unknown action type: {action.type}", retryable=False)

        payload = context.submitted_answer
        if payload is None:
            unsubmitted = _unsubmitted_answer(context, max_agent_turns)
            context.submitted_answer = unsubmitted
            return _judge_route("format", outcome=f"no submission; {unsubmitted.reasoning}")
        if isinstance(payload, NoAnswerPossible):
            return _judge_route("format", outcome="answer payload is already a no-answer result")
        if not isinstance(payload, AnswerCandidate):
            return _judge_route("format", outcome=f"unsupported answer payload type {type(payload).__name__}")

        payload.auto_publish = True
        if judge_handler is None:
            return _judge_route("format", outcome="judging disabled; keeping the submitted payload")

        judgment: JudgeResult = await judge_handler.judge_answer(
            question=context.user_text or "",
            answer=payload.response,
            session_id=context.session_id,
        )
        if judgment.passed:
            logger.debug("Answer passed judgment without need for repair.")
            return _judge_route("format", outcome="judgment passed")

        repairs_used: int = state.get("repairs_used", 0)
        if repairs_used >= max_repairs:
            logger.debug(f"Answer failed judgment after {repairs_used} repairs; auto-publish disabled.")
            payload.auto_publish = False
            return _judge_route(
                "format",
                outcome=f"judgment failed; {repairs_used} repairs exhausted; auto-publish disabled",
            )

        repair_message = HumanMessage(
            content=repair_prompt.format(
                question=context.user_text or "",
                category=context.category.name if context.category is not None else "",
                answer=payload.response,
                judgment_reasoning=judgment.reasoning,
                repair_instructions=judgment.repair_instructions or "Please improve the answer.",
            )
        )
        context.submitted_answer = None
        logger.debug(f"Answer failed judgment; requesting repair {repairs_used + 1} of {max_repairs}.")
        return _judge_route(
            "agent_loop",
            update={"messages": [repair_message], "repairs_used": repairs_used + 1},
            outcome=f"judgment failed; requesting repair {repairs_used + 1} of {max_repairs}",
        )

    return judge_node


def _sanitize_asterisks(text: str) -> str:
    """Remove Markdown asterisk emphasis from the given text.

    Mirrors the legacy answer post-processing: triple asterisks are removed first,
    then double, then single-star emphasis while list markers (`* item`) are kept.

    Parameters:
        text (str): Text to sanitize.

    Returns:
        str: The sanitized text.
    """
    if not text:
        return text
    text = re.sub(r"\*\*\*(.+?)\*\*\*", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"\1", text, flags=re.DOTALL)
    return text


def _craft_kb_document_urls(
    documents: list[DocumentDict],
    zammad_base_url: str,
    knowledge_base_id: str | None,
) -> None:
    """Craft Zammad knowledge-base URLs for cited documents, in place.

    Mirrors the legacy URL crafting: the agent only sees and cites article IDs, and
    the public deep link is crafted server-side from the configured Zammad base URL
    and knowledge base ID.

    Parameters:
        documents (list[DocumentDict]): Documents cited in the answer; modified in place.
        zammad_base_url (str): Configured Zammad base URL.
        knowledge_base_id (str | None): Configured knowledge base ID; None disables
            URL crafting and drops agent-supplied URLs for cited KB articles.
    """
    if not knowledge_base_id:
        cited_kb_article = False
        for document in documents:
            if document.id:
                cited_kb_article = True
                document.url = None
        if cited_kb_article:
            logger.warning(
                "Agent cited knowledge base article IDs but 'zammad.knowledge_base_id' is not "
                "configured; no document URLs could be crafted."
            )
        return
    for document in documents:
        if document.id:
            document.url = f"{zammad_base_url}#knowledge_base/{knowledge_base_id}/locale/de-de/answer/{document.id}"


def build_format_node(
    format_answer: FormatAnswer,
    *,
    ai_answer_disclaimer: str | None,
    zammad_base_url: str,
    knowledge_base_id: str | None,
) -> GraphNode:
    """Build the format node that renders and post-processes the final answer.

    The node formats the submitted `AnswerCandidate` through the injected format
    chain and applies the legacy post-processing in the legacy order: asterisk
    sanitization of response and subject, knowledge-base URL crafting, and the AI
    answer disclaimer. A failing format chain is logged and skipped, keeping the
    unformatted candidate, exactly like the legacy behavior. Non-candidate payloads
    (`StaticAnswer`, `NoAnswerPossible`) pass through unchanged.

    Parameters:
        format_answer (FormatAnswer): The format chain callable receiving the
            candidate and the session id.
        ai_answer_disclaimer (str | None): Disclaimer prepended to the response;
            None disables it.
        zammad_base_url (str): Configured Zammad base URL for knowledge-base links.
        knowledge_base_id (str | None): Configured knowledge base ID for the links.

    Returns:
        Callable[[AgentGraphState], Awaitable[Any]]: The `format` node.
    """

    async def format_node(state: AgentGraphState) -> dict[str, Any] | None:
        """Format the submitted answer and apply the legacy post-processing.

        Parameters:
            state (AgentGraphState): Current graph state (unused).

        Returns:
            dict[str, Any]: State update echoing the formatted answer (or a skip
            note for non-candidate payloads) so the trace shows the step's output.
        """
        del state
        runtime = get_runtime(AgentContext)
        payload = runtime.context.submitted_answer
        if not isinstance(payload, AnswerCandidate):
            return {"formatted_answer": f"skipped: payload is {type(payload).__name__}, not an AnswerCandidate"}
        try:
            formatted: AnswerCandidate = await format_answer(payload, session_id=runtime.context.session_id)
            payload.response = formatted.response
            payload.subject = formatted.subject
        except Exception:
            logger.error("Failed to format final answer.", exc_info=True)
        payload.response = _sanitize_asterisks(payload.response)
        if payload.subject:
            payload.subject = _sanitize_asterisks(payload.subject)
        _craft_kb_document_urls(payload.documents, zammad_base_url, knowledge_base_id)
        if ai_answer_disclaimer:
            payload.response = f"{ai_answer_disclaimer}\n\n{payload.response}"
        return {"formatted_answer": payload.response}

    return format_node


def build_response_guardrails_node(
    guardrail_service: GuardrailEvaluator,
) -> GraphNode:
    """Build the node that evaluates the response guardrails on the final answer.

    The node evaluates the formatted `AnswerCandidate` response, preserving the
    legacy order in which the guardrails see exactly the text that would be posted.
    An evaluation failure raises a retryable `TriageError`; a blocked response
    raises `GuardrailBlockedError`. Non-candidate payloads pass through unchanged.

    Parameters:
        guardrail_service (GuardrailEvaluator): The guardrail service to evaluate with.

    Returns:
        Callable[[AgentGraphState], Awaitable[Any]]: The `guardrails_response` node.
    """

    async def response_guardrails_node(state: AgentGraphState) -> dict[str, Any] | None:
        """Evaluate the response guardrails and raise on blocked or failed evaluation.

        Parameters:
            state (AgentGraphState): Current graph state (unused).

        Returns:
            dict[str, Any]: State update echoing the guardrail outcome, so the
            trace shows the step's output.

        Raises:
            TriageError: If the guardrail evaluation fails; retryable.
            GuardrailBlockedError: If the generated response is blocked by guardrails.
        """
        del state
        runtime = get_runtime(AgentContext)
        payload = runtime.context.submitted_answer
        if not isinstance(payload, AnswerCandidate):
            return {"response_guardrails": f"skipped: payload is {type(payload).__name__}, not an AnswerCandidate"}
        try:
            result: bool = await guardrail_service.evaluate_response(
                text=runtime.context.user_text or "",
                response=payload.response,
                toxicity_labels=GUARDRAIL_TOXICITY_LABELS,
            )
        except GuardrailEvaluationError as e:
            logger.error("Guardrail evaluation failed for the generated response.", exc_info=True)
            raise TriageError("Guardrail evaluation failed for the generated response", retryable=True) from e
        if guardrail_service.settings.enabled and guardrail_service.settings.block_on_high_risk and not result:
            logger.warning("Generated response blocked by guardrails.")
            raise GuardrailBlockedError("Generated response failed safety checks", retryable=False)
        outcome = "passed" if result else "not blocked: block_on_high_risk is disabled"
        return {"response_guardrails": outcome}

    return response_guardrails_node


def build_agent_graph(
    *,
    loop: Any,
    guardrail_service: GuardrailEvaluator,
    kb_context_builder: KBContextBuilder,
    query_model: BaseChatModel,
    judge_handler: AnswerJudge | None,
    repair_prompt: str,
    max_repairs: int,
    max_agent_turns: int,
    format_answer: FormatAnswer,
    ai_answer_disclaimer: str | None,
    zammad_base_url: str,
    knowledge_base_id: str | None,
) -> Any:
    """Build the full agent graph for the ticket and answer modes.

    The graph runs the entry guardrails, seeds the knowledge-base context, executes
    the agent loop, judges and repairs the submitted answer, formats it, and
    evaluates the response guardrails. The result is transported through the run's
    `AgentContext` (`submitted_answer`, routing fields), which the facade consumes.

    Parameters:
        loop (Any): The compiled agent loop from `build_agent_loop`.
        guardrail_service (GuardrailEvaluator): Guardrail service for the entry and
            response nodes.
        kb_context_builder (KBContextBuilder): Knowledge-base context builder for the
            entry seed.
        query_model (BaseChatModel): Model passed through to the KB builder.
        judge_handler (AnswerJudge | None): Judge for the drafted answer; None skips
            judging.
        repair_prompt (str): Resolved repair prompt template.
        max_repairs (int): Maximum number of repair re-entries per run.
        max_agent_turns (int): Maximum number of model calls per run, used by the
            judge node to distinguish turn-budget exhaustion from a missing
            submission.
        format_answer (FormatAnswer): Format chain callable for the final answer.
        ai_answer_disclaimer (str | None): Disclaimer prepended to the response.
        zammad_base_url (str): Configured Zammad base URL for knowledge-base links.
        knowledge_base_id (str | None): Configured knowledge base ID for the links.

    Returns:
        Any: The compiled agent graph. Invoke it with `{"messages": [user_message]}`
        and the run's `AgentContext`.
    """
    # ty's TypedDictLikeV1 bound does not accept TypedDict-based state schemas from
    # langgraph's stubs; the runtime behavior is covered by the integration tests.
    builder = StateGraph(AgentGraphState, context_schema=AgentContext)  # ty: ignore[invalid-argument-type]
    builder.add_node("guardrails_input", build_guardrails_input_node(guardrail_service))
    builder.add_node("kb_seed", build_kb_seed_node(kb_context_builder, query_model))
    # The judge node's Command annotation targets this node name; keep both in sync.
    builder.add_node("agent_loop", loop)
    builder.add_node("judge", build_judge_node(judge_handler, repair_prompt, max_repairs, max_agent_turns))
    builder.add_node(
        "format",
        build_format_node(
            format_answer,
            ai_answer_disclaimer=ai_answer_disclaimer,
            zammad_base_url=zammad_base_url,
            knowledge_base_id=knowledge_base_id,
        ),
    )
    builder.add_node("guardrails_response", build_response_guardrails_node(guardrail_service))
    builder.add_edge(START, "guardrails_input")
    builder.add_edge("guardrails_input", "kb_seed")
    builder.add_edge("kb_seed", "agent_loop")
    builder.add_edge("agent_loop", "judge")
    # The judge node routes exclusively via Command (repair re-entry or format);
    # no static edge leaves the judge, so both targets never run in parallel.
    builder.add_edge("format", "guardrails_response")
    builder.add_edge("guardrails_response", END)
    return builder.compile()


def build_triage_graph(
    *,
    loop: Any,
    guardrail_service: GuardrailEvaluator,
) -> Any:
    """Build the triage-mode graph serving `/api/v1/triage`.

    The graph evaluates input guardrails with a loop that only offers `route_request` and
    `submit_triage`, and ends right after the loop because there is no answer
    payload to judge or format. The facade reads the routing outcome from the
    run's `AgentContext`.

    Parameters:
        loop (Any): The compiled triage loop from `build_agent_loop`.
        guardrail_service (GuardrailEvaluator): Guardrail service for the entry node.

    Returns:
        Any: The compiled triage graph. Invoke it with `{"messages": [user_message]}`
        and the run's `AgentContext`.
    """
    # ty's TypedDictLikeV1 bound does not accept TypedDict-based state schemas from
    # langgraph's stubs; the runtime behavior is covered by the integration tests.
    builder = StateGraph(AgentGraphState, context_schema=AgentContext)  # ty: ignore[invalid-argument-type]
    builder.add_node("guardrails_input", build_guardrails_input_node(guardrail_service))
    builder.add_node("agent_loop", loop)
    builder.add_edge(START, "guardrails_input")
    builder.add_edge("guardrails_input", "agent_loop")
    builder.add_edge("agent_loop", END)
    return builder.compile()


__all__: list[str] = [
    "AgentGraphState",
    "AnswerJudge",
    "GuardrailEvaluator",
    "build_agent_graph",
    "build_agent_loop",
    "build_format_node",
    "build_guardrails_input_node",
    "build_judge_node",
    "build_kb_seed_node",
    "build_response_guardrails_node",
    "build_triage_graph",
]
