"""Routing prompt assembly for the `route_request` tool.

This module isolates how the classification prompt for the categorize sub-call is
composed:

- The `route_request` categorize sub-call consumes the composed prompt through the
  `RoutingPromptAssembler` interface.
- `ConfiguredRoutingPromptAssembler` is the production implementation built from
  `ZammadAISettings`. It resolves the configured prompt sources at startup and
  returns the composed payload on every call, so the tool never needs to know
  which prompt layout is active.
- Two layouts are supported:
  - **Legacy composition** (no `triage.prompt_blocks` configured): the Jinja2-rendered
    `triage.prompt.md` skeleton with the role, categories, and examples prompt-map
    entries, mirroring the `TriageService` prompt setup behavior-neutrally.
  - **Block-based composition** (`triage.prompt_blocks` configured): the routing-policy
    block plus a validation scaffold as the system prompt, the per-category blocks
    joined in configured category order, and the examples block. The block sources
    reuse the `string`/`file`/`langfuse` machinery per block.

The assembled payload must remain valid input for
`app.triage.genai_handler.GenAIHandler.categorize_ticket`.
"""

from dataclasses import dataclass, field
from logging import Logger
from pathlib import Path
from typing import Protocol

from langfuse.model import PromptClient

from app.errors import TriageError
from app.observe.langfuse import LangfuseClient, LangfuseError
from app.settings import ZammadAISettings
from app.settings.answer import LangfusePromptConfig, PromptSourceConfig
from app.settings.langfuse import LangfusePrompt
from app.settings.triage import (
    FileTriagePrompts,
    LangfuseTriagePrompts,
    StringTriagePrompts,
    TriagePrompt,
    TriageSettings,
)
from app.utils.context_builders import build_judge_context, build_triage_context
from app.utils.jinja2 import PromptTemplateRenderer, get_template_renderer
from app.utils.logging import getLogger
from app.utils.paths import get_prompts_dir
from app.utils.prompts import ResolvedPrompt, load_prompt, resolve_prompt_config, resolve_prompt_source

logger: Logger = getLogger("zammad-ai.agent.prompts")

# Scaffold for the block-based layout: the structural sections of the legacy
# `triage.prompt.md` skeleton that are assembler mechanics rather than routing
# knowledge. `{categories_prompt}` and `{examples}` are chain variables substituted
# by the categorization chain at invoke time; the Jinja2 parts render at startup.
_BLOCK_SCAFFOLD_TEMPLATE = """<categories>
# Definitions of available categories:
{categories_prompt}

# Available categories:

{% for category in categories %}- **{{ category.name }}** (auto_publish: {{ category.auto_publish|lower }})
{% endfor %}
</categories>

<examples>
{examples}
</examples>

<validation>
Before output, ensure:
✓ Category exists in the list
✓ The category field is an object with a name field, for example: {% raw %}{{"name": "Fragen"}}{% endraw %}. Never return category as a plain string.
✓ Confidence aligns with justification
✓ Extracted values (if applicable) follow the specified format
✓ Decision is based on the current message (not quotes)
✓ Output matches the CategorizationResult schema exactly
</validation>

Categorize the request now, precisely and with justification."""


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
            and string sources. Block-based composition links the policy block.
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


class ConfiguredRoutingPromptAssembler:
    """Production assembler composing the classification prompt from settings.

    Resolves the configured prompt sources once at initialization — mirroring the
    `TriageService` prompt setup — and renders all Jinja2 templates eagerly, so
    `assemble()` is a cheap lookup returning an immutable payload. Langfuse sources
    are fetched at initialization; failures are wrapped into `TriageError` exactly
    like the legacy triage initialization.
    """

    def __init__(self, settings: ZammadAISettings, langfuse_client: LangfuseClient | None = None) -> None:
        """Resolve and compose the configured prompt layout.

        Parameters:
            settings (ZammadAISettings): Configuration whose triage prompt settings
                select the layout: `triage.prompt_blocks` (block-based) takes
                precedence over the legacy `triage.prompts` prompt map.
            langfuse_client (LangfuseClient | None): Client used to fetch Langfuse
                prompt sources; created internally when any source requires one and
                none is injected (useful for tests).

        Raises:
            ValueError: If triage settings are missing or a configured category has
                no category block.
            TriageError: If a Langfuse prompt source cannot be fetched.
        """
        if settings.triage is None:
            raise ValueError("Triage settings are required but not configured")
        triage = settings.triage

        prompts_dir = get_prompts_dir()
        renderer = get_template_renderer([prompts_dir])
        context: dict[str, object] = {
            **build_triage_context(settings, triage.categories),
            **build_judge_context(settings),
        }

        if triage.prompt_blocks is not None:
            self._prompts: RoutingPrompts = self._compose_blocks(
                triage=triage, renderer=renderer, context=context, langfuse_client=langfuse_client
            )
        else:
            self._prompts = self._compose_legacy(
                prompts=triage.prompts,
                prompts_dir=prompts_dir,
                renderer=renderer,
                context=context,
                langfuse_client=langfuse_client,
            )

    def assemble(self) -> RoutingPrompts:
        """Compose the classification prompt payload for the categorize sub-call.

        Returns:
            RoutingPrompts: The composed prompt strings, the optional Langfuse prompt
            reference for trace linking, and the prompt versions.
        """
        return self._prompts

    def _compose_legacy(
        self,
        *,
        prompts: StringTriagePrompts | FileTriagePrompts | LangfuseTriagePrompts,
        prompts_dir: Path,
        renderer: PromptTemplateRenderer,
        context: dict[str, object],
        langfuse_client: LangfuseClient | None,
    ) -> RoutingPrompts:
        """Compose the payload from the legacy three-key prompt map.

        Mirrors the `TriageService` prompt setup: the prompt-map entries become the
        chain variables, and the Jinja2-rendered `triage.prompt.md` skeleton becomes
        the system prompt.

        Parameters:
            prompts (StringTriagePrompts | FileTriagePrompts | LangfuseTriagePrompts): The configured legacy triage prompts.
            prompts_dir (Path): Prompts directory holding the skeleton template.
            renderer (PromptTemplateRenderer): Jinja2 template renderer.
            context (dict[str, object]): Jinja2 context for the skeleton rendering.
            langfuse_client (LangfuseClient | None): Client for Langfuse prompt sources.

        Returns:
            RoutingPrompts: The composed legacy payload.

        Raises:
            TriageError: If a Langfuse prompt source cannot be fetched.
        """
        if langfuse_client is None and isinstance(prompts, LangfuseTriagePrompts):
            langfuse_client = LangfuseClient()

        resolved_prompts: dict[TriagePrompt, ResolvedPrompt] = {}
        for name, source in prompts.prompt_map.items():
            try:
                resolved_prompts[name] = resolve_prompt_source(source, langfuse_client=langfuse_client)
            except LangfuseError as e:
                prompt_name = source.name if isinstance(source, LangfusePrompt) else str(source)
                logger.error(
                    f"Failed to initialize routing prompts from Langfuse for '{prompt_name}'.",
                    exc_info=True,
                )
                raise TriageError("Routing prompt initialization failed due to Langfuse prompt retrieval error.") from e

        scaffold = renderer.render_template(load_prompt(prompts_dir / "triage" / "triage.prompt.md"), context)
        return RoutingPrompts(
            system_prompt=scaffold,
            role_description=resolved_prompts["role"].content,
            categories_prompt=resolved_prompts["categories"].content,
            examples=resolved_prompts["examples"].content,
            langfuse_prompt=resolved_prompts["categories"].langfuse_prompt,
            prompt_versions={name: resolved.version for name, resolved in resolved_prompts.items()},
        )

    def _compose_blocks(
        self,
        *,
        triage: TriageSettings,
        renderer: PromptTemplateRenderer,
        context: dict[str, object],
        langfuse_client: LangfuseClient | None,
    ) -> RoutingPrompts:
        """Compose the payload from the block-based prompt structure.

        The policy block becomes the system prompt together with the validation
        scaffold, the per-category blocks are joined in configured category order as
        the `categories_prompt` chain variable, and the examples block becomes the
        `examples` chain variable. All blocks are Jinja2-rendered with the triage
        context before composition.

        Parameters:
            triage (TriageSettings): Triage settings holding the configured prompt blocks.
            renderer (PromptTemplateRenderer): Jinja2 template renderer.
            context (dict[str, object]): Jinja2 context for block rendering.
            langfuse_client (LangfuseClient | None): Client for Langfuse prompt sources.

        Returns:
            RoutingPrompts: The composed block-based payload.

        Raises:
            ValueError: If a configured category has no category block.
            TriageError: If a Langfuse prompt source cannot be fetched.
        """
        blocks = triage.prompt_blocks
        assert blocks is not None

        category_blocks = blocks.category_blocks
        configured_names = [category.name for category in triage.categories]
        missing_blocks = [name for name in configured_names if name not in category_blocks]
        if missing_blocks:
            raise ValueError(f"Category blocks are missing for configured categories: {missing_blocks}")

        if langfuse_client is None and any(
            isinstance(source, LangfusePromptConfig)
            for source in [blocks.policy, blocks.examples, *category_blocks.values()]
        ):
            langfuse_client = LangfuseClient()

        resolved_policy = self._resolve_block("policy", blocks.policy, langfuse_client)
        resolved_examples = self._resolve_block("examples", blocks.examples, langfuse_client)
        resolved_category_blocks = {
            name: self._resolve_block(f"categories/{name}", source, langfuse_client)
            for name, source in category_blocks.items()
        }

        rendered_policy = renderer.render_template(resolved_policy.content, context)
        rendered_examples = renderer.render_template(resolved_examples.content, context)
        rendered_category_blocks = {
            name: renderer.render_template(resolved.content, context)
            for name, resolved in resolved_category_blocks.items()
        }
        categories_prompt = "\n\n".join(rendered_category_blocks[name] for name in configured_names)
        scaffold = renderer.render_template(_BLOCK_SCAFFOLD_TEMPLATE, context)

        langfuse_prompt = resolved_policy.langfuse_prompt
        if langfuse_prompt is None:
            langfuse_prompt = next(
                (
                    resolved.langfuse_prompt
                    for resolved in resolved_category_blocks.values()
                    if resolved.langfuse_prompt
                ),
                None,
            )
        prompt_versions: dict[str, int | None] = {
            "policy": resolved_policy.version,
            "examples": resolved_examples.version,
            **{name: resolved.version for name, resolved in resolved_category_blocks.items()},
        }

        return RoutingPrompts(
            system_prompt=f"{rendered_policy}\n\n{scaffold}",
            role_description="",
            categories_prompt=categories_prompt,
            examples=rendered_examples,
            langfuse_prompt=langfuse_prompt,
            prompt_versions=prompt_versions,
        )

    def _resolve_block(
        self,
        label: str,
        source: PromptSourceConfig,
        langfuse_client: LangfuseClient | None,
    ) -> ResolvedPrompt:
        """Resolve a single prompt block from its configured source.

        Parameters:
            label (str): Block label used in error messages (for example `policy`
                or `categories/Fragen`).
            source (PromptSourceConfig): The configured block source (string, file,
                or Langfuse).
            langfuse_client (LangfuseClient | None): Client for Langfuse prompt sources.

        Returns:
            ResolvedPrompt: The resolved block content and optional Langfuse metadata.

        Raises:
            TriageError: If a Langfuse prompt source cannot be fetched.
        """
        try:
            return resolve_prompt_config(source, langfuse_client=langfuse_client)
        except LangfuseError as e:
            prompt_name = source.prompt.name if isinstance(source, LangfusePromptConfig) else str(source)
            logger.error(
                f"Failed to initialize routing prompt block '{label}' from Langfuse for '{prompt_name}'.",
                exc_info=True,
            )
            raise TriageError("Routing prompt initialization failed due to Langfuse prompt retrieval error.") from e


__all__: list[str] = [
    "ConfiguredRoutingPromptAssembler",
    "RoutingPromptAssembler",
    "RoutingPrompts",
]
