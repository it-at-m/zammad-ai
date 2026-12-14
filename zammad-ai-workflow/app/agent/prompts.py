"""Routing prompt assembly seam for the `route_request` tool (stub).

This module isolates how the classification prompt for the categorize sub-call is
composed:

- The `route_request` categorize sub-call consumes the legacy composed prompt
  (`triage.prompt.md` rendered with role, categories, and examples) through the
  `RoutingPromptAssembler` interface.
- The first implementation reproduces that legacy composition behavior-neutrally,
  extracted from the `TriageService` prompt setup.
- A later swap replaces the implementation with a block-based layout (routing policy,
  per-category blocks, examples) assembled from Langfuse-managed blocks in one small
  change touching only this module; the tool and the graph stay untouched.

The assembled payload must remain valid input for
`app.triage.genai_handler.GenAIHandler.categorize_ticket`.
"""

from dataclasses import dataclass, field
from typing import Protocol

from langfuse.model import PromptClient


@dataclass(frozen=True, slots=True)
class RoutingPrompts:
    """Composed classification prompt payload for the categorize sub-call.

    Attributes:
        system_prompt (str): Fully composed classification chain prompt. Legacy
            composition: the Jinja2-rendered `triage.prompt.md`. Block-based
            composition: routing policy plus validation scaffold.
        role_description (str): Role fragment injected as the `role_description`
            chain variable. Legacy: `role.prompt.md`. Block-based: empty, because
            the routing-policy block subsumes it.
        categories_prompt (str): Category knowledge injected as the
            `categories_prompt` chain variable. Legacy: `categories.prompt.md`.
            Block-based: the per-category blocks joined in configured order.
        examples (str): Few-shot examples block (`examples.prompt.md`); kept
            unchanged in both layouts.
        langfuse_prompt (PromptClient | None): Langfuse prompt reference linked to
            the categorization trace for prompt-version tracking; None for file
            and string sources.
        prompt_versions (dict[str, int | None]): Prompt name to Langfuse version
            (or None) for `/api/v1/prompt_versions` reporting.
    """

    system_prompt: str
    role_description: str
    categories_prompt: str
    examples: str
    langfuse_prompt: PromptClient | None = None
    prompt_versions: dict[str, int | None] = field(default_factory=dict)


class RoutingPromptAssembler(Protocol):
    """Interface that produces the composed classification prompt for the route tool.

    Implementations resolve the configured prompt sources (string, file, or Langfuse
    blocks) at startup and return the composed payload on every call, so the
    `route_request` tool never needs to know which prompt layout is active.
    """

    def assemble(self) -> RoutingPrompts:
        """Compose the classification prompt payload for the categorize sub-call.

        Returns:
            RoutingPrompts: The composed prompt strings, the optional Langfuse prompt
            reference for trace linking, and the prompt versions.
        """
        ...
