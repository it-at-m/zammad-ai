"""AgentContext contract for the agentic loop.

This model defines exactly which fields `route_request` writes and which fields the
submit gate and the deterministic loop exit read.

Contract:

- `route_request` writes: `category`, `action`, `categorization`, `categorize_attempts`.
- `route_request` reads: `user_text` (the prepared classifier input the facade sets
  before the loop starts) and `session_id` (the Langfuse session id forwarded to
  the categorize and extraction sub-calls).
- Submit gate (middleware) reads: `category` and `action` — `submit_answer` /
  `submit_no_answer` / `submit_triage` tool calls are rejected until a successful
  `route_request` call has set both, and rejected again once a result was submitted.
- Submit tools write: `submitted_answer` (`submit_answer` / `submit_no_answer`) and
  `submitted_triage` / `submitted_triage_note` (`submit_triage`) — the transport for
  the finished payload out of the loop. The judge node may overwrite
  `submitted_answer` deterministically (the configured `StaticAnswer` text, or a
  `NoAnswerPossible` for `NoAction` runs and exhausted turn budgets) and clears it
  before a repair re-entry so the submit gate accepts a corrected submission.
- Deterministic loop exit reads: `action` — when the resolved action type is not
  `AIAnswer` (`NoAction` / `StaticAnswer`) the loop ends without a submit call — and
  the submitted payload fields, which end the loop before the next model call.
- The private `_submit_lock` serializes each submit call's gate check and tool
  execution per run, because the tool node executes concurrent tool calls of one
  model message via `asyncio.gather`; it is released on validation failure so a
  corrected submission can proceed. `route_request` holds the same lock for its
  whole routing body and skips storing when a terminal submission already
  exists, so routing cannot change after a terminal submission was accepted.
- The turn budget middleware increments `agent_turns` before every model call and
  ends the loop deterministically once `pipeline.max_agent_turns` model calls were
  made; the counter lives in the context, so the budget spans repair re-entries
  into the loop subgraph. The judge node maps an unsubmitted exhausted run to the
  `NoAnswerPossible` path.
- `knowledgebase_context` is seeded once at graph entry by the `_build_kb_context`
  helper exported from `app.answer.middleware`; the knowledge-base middleware then
  skips its own query generation.
"""

from asyncio import Lock

from pydantic import BaseModel, Field, PrivateAttr

from app.answer.dlf import DLFClient
from app.answer.knowledgebase import QdrantKBClient
from app.models.answer import AnswerCandidate, NoAnswerPossible, StaticAnswer
from app.models.triage import CategorizationResult
from app.settings.triage import Action, Category


class AgentContext(BaseModel):
    """Runtime context for one agentic loop run.

    Carries the retrieval clients and seeded knowledge-base context the retrieval
    tools and middleware use, plus the routing and submit state written by the
    loop's tools and read by the middleware and the deterministic loop exit.
    """

    _submit_lock: Lock = PrivateAttr(default_factory=Lock)

    model_config = {
        "arbitrary_types_allowed": True,  # Allow arbitrary types like QdrantKBClient and DLFClient
    }

    qdrant_kb_client: QdrantKBClient
    dlf_client: DLFClient | None
    knowledgebase_context: str | None = None
    searched_laws: set[str] = Field(default_factory=set)

    user_text: str | None = Field(
        default=None,
        description=(
            "Prepared ticket message (preparsed, attachments resolved, truncated) set by the "
            "facade before the loop starts; read by `route_request` as the classifier input."
        ),
    )
    session_id: str | None = Field(
        default=None,
        description=(
            "Langfuse session id for this run; forwarded by `route_request` to the categorize "
            "and extraction sub-calls so all attempts share one Langfuse session."
        ),
    )
    category: Category | None = Field(
        default=None,
        description=(
            "Category resolved by `route_request`; None until the first successful routing. Read by the submit gate."
        ),
    )
    action: Action | None = Field(
        default=None,
        description=(
            "Action resolved by `route_request`; None until the first successful routing. "
            "Read by the submit gate and by the deterministic loop exit (a non-AIAnswer "
            "action ends the loop without a submit call)."
        ),
    )
    categorization: CategorizationResult | None = Field(
        default=None,
        description=(
            "Full categorization outcome written by `route_request`; source of reasoning, "
            "confidence, and extracted_values for the final triage result."
        ),
    )
    categorize_attempts: int = Field(
        default=0,
        description=(
            "Number of categorize sub-calls issued by `route_request` in this run; bounded by "
            "the `pipeline.max_categorize_attempts` setting before `TriageCategoryWrongError` "
            "is raised with the last confidence."
        ),
    )
    agent_turns: int = Field(
        default=0,
        description=(
            "Number of model calls the loop has made in this run; incremented by the turn "
            "budget middleware before each model call and bounded by `pipeline.max_agent_turns`. "
            "Lives in the context so the budget spans repair re-entries into the loop subgraph."
        ),
    )
    submitted_answer: AnswerCandidate | StaticAnswer | NoAnswerPossible | None = Field(
        default=None,
        description=(
            "Validated payload written by `submit_answer` or `submit_no_answer`, or synthesized "
            "deterministically by the judge node for `StaticAnswer` actions and exhausted turn "
            "budgets. None until the run finished. Read by the deterministic loop exit and "
            "consumed by the facade."
        ),
    )
    submitted_triage: bool = Field(
        default=False,
        description=(
            "Set by `submit_triage` to signal that the routing decision is final. Read by the "
            "deterministic loop exit and consumed by the facade."
        ),
    )
    submitted_triage_note: str | None = Field(
        default=None,
        description="Optional note carried by `submit_triage` alongside the routing decision.",
    )
