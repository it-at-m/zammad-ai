"""AgentContext contract for the agentic loop (stub).

This model defines exactly which fields `route_request` writes and which fields the
submit gate and the deterministic loop exit read.

Contract:

- `route_request` writes: `category`, `action`, `categorization`, `categorize_attempts`.
- Submit gate (middleware) reads: `category` and `action` — `submit_answer` /
  `submit_no_answer` / `submit_triage` tool calls are rejected until a successful
  `route_request` call has set both.
- Deterministic loop exit reads: `action` — when the resolved action type is not
  `AIAnswer` (`NoAction` / `StaticAnswer`) the loop ends without a submit call.
- `knowledgebase_context` (inherited) is seeded once at graph entry by the
  `_build_kb_context` helper exported from `app.answer.middleware`; the existing
  knowledge-base middleware then skips its own query generation.
"""

from pydantic import Field

from app.answer.agent import AgentContext as AnswerAgentContext
from app.models.triage import CategorizationResult
from app.settings.triage import Action, Category


class AgentContext(AnswerAgentContext):
    """Runtime context for the agentic loop, extending the answer agent context.

    Inherits `qdrant_kb_client`, `dlf_client`, `knowledgebase_context`, and
    `searched_laws` from `app.answer.agent.AgentContext`, so the existing
    knowledge-base and context-trimming middleware keep working unchanged.
    """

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
