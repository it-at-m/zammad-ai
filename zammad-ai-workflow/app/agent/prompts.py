"""Routing prompt assembly seam for the `route_request` tool.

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
from logging import Logger
from typing import Protocol

from langfuse.model import PromptClient

from app.errors import TriageError
from app.settings import ZammadAISettings
from app.settings.triage import (
    FileTriagePrompts,
    LangfuseTriagePrompts,
    StringTriagePrompts,
    TriagePrompt,
)
from app.utils.context_builders import build_judge_context, build_triage_context
from app.utils.jinja2 import get_template_renderer
from app.utils.logging import getLogger
from app.utils.paths import get_prompts_dir
from app.utils.prompts import load_prompt

logger: Logger = getLogger("zammad-ai.agent.prompts")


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


class LegacyRoutingPromptAssembler:
    """Legacy behavior-neutral assembler reproducing the `TriageService` prompt setup.

    The assembler resolves the configured prompt sources (raw strings, files, or
    Langfuse references) once at construction, renders the composed classification
    system prompt from `triage/triage.prompt.md` with the legacy Jinja2 context
    (`build_triage_context` merged with `build_judge_context`), and serves the frozen
    payload on every `assemble` call. Langfuse resolution failures raise a
    `TriageError` with the legacy initialization message.

    The remaining legacy rendered system prompts (`days_since_request`,
    `processing_id`) are not part of the categorize sub-call; the facade owns their
    `GenAIHandler` wiring.
    """

    def __init__(self, settings: ZammadAISettings) -> None:
        """Resolve prompt sources and compose the classification payload.

        Parameters:
            settings (ZammadAISettings): Application settings holding the triage
                configuration (prompt sources, categories) and the answer/judge
                configuration consumed by the Jinja2 rendering context.

        Raises:
            TriageError: If a Langfuse prompt source fails to resolve.
            FileNotFoundError: If a file prompt source does not exist.
            ValueError: If the configured prompt source type is unknown.
        """
        triage = settings.triage
        if triage is None:
            raise ValueError("Triage settings are required but not configured")

        prompts: dict[TriagePrompt, tuple[str, int | None]]
        prompt_versions: dict[str, int | None]
        categories_langfuse_prompt: PromptClient | None = None
        if isinstance(triage.prompts, LangfuseTriagePrompts):
            from app.observe import LangfuseClient, LangfuseError

            langfuse_client = LangfuseClient()
            prompts = {}
            prompt_versions = {}
            for name, prompt in triage.prompts.prompt_map.items():
                try:
                    if name == "categories":
                        categories_prompt, version, categories_langfuse_prompt = (
                            langfuse_client.get_prompt_with_reference(
                                prompt_name=prompt.name,
                                prompt_label=prompt.label,
                                prompt_version=prompt.version,
                            )
                        )
                        prompts[name] = (categories_prompt, version)
                    else:
                        prompts[name] = langfuse_client.get_prompt(
                            prompt_name=prompt.name,
                            prompt_label=prompt.label,
                            prompt_version=prompt.version,
                        )
                except LangfuseError as e:
                    logger.error(
                        f"Failed to initialize triage prompts from Langfuse for '{prompt.name}'.",
                        exc_info=True,
                    )
                    raise TriageError("Triage initialization failed due to Langfuse prompt retrieval error.") from e
                prompt_versions[prompt.name] = prompts[name][1]
        elif isinstance(triage.prompts, FileTriagePrompts):
            prompts = {name: (load_prompt(path), None) for name, path in triage.prompts.prompt_map.items()}
            prompt_versions = {}
        elif isinstance(triage.prompts, StringTriagePrompts):
            prompts = {name: (text, None) for name, text in triage.prompts.prompt_map.items()}
            prompt_versions = {}
        else:
            raise ValueError("Invalid type for triage prompts in configuration")

        # Render the composed classification system prompt with the legacy context.
        prompts_dir = get_prompts_dir()
        renderer = get_template_renderer([prompts_dir])
        triage_context = build_triage_context(settings, triage.categories)
        judge_context = build_judge_context(settings)
        system_prompt_context = {**triage_context, **judge_context}
        triage_template = load_prompt(prompts_dir / "triage" / "triage.prompt.md")

        self._prompts = RoutingPrompts(
            system_prompt=renderer.render_template(triage_template, system_prompt_context),
            role_description=prompts.get("role", ("", None))[0],
            categories_prompt=prompts.get("categories", ("", None))[0],
            examples=prompts.get("examples", ("", None))[0],
            langfuse_prompt=categories_langfuse_prompt,
            prompt_versions=prompt_versions,
        )

    def assemble(self) -> RoutingPrompts:
        """Compose the classification prompt payload for the categorize sub-call.

        Returns:
            RoutingPrompts: The payload resolved and rendered at construction.
        """
        return self._prompts
