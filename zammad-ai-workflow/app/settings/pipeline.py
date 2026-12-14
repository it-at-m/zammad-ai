"""Pipeline settings for the agentic loop."""

from pydantic import BaseModel, Field, PositiveInt


class PipelineSettings(BaseModel):
    """Budgets for the agentic loop that replaces the fixed triage → answer pipeline."""

    max_agent_turns: PositiveInt = Field(
        default=25,
        description=(
            "Maximum number of model turns the agent loop may take per run. Exhaustion "
            "maps to the NoAnswerPossible path instead of an error."
        ),
    )
    max_categorize_attempts: PositiveInt = Field(
        default=3,
        description=(
            "Maximum number of categorize sub-calls the route_request tool issues before "
            "TriageCategoryWrongError is raised with the last model confidence."
        ),
    )
