"""Tests for the block-based triage prompt structure and its validation.

The block layout (`policy`, per-category `category_blocks`, `examples`) is the target
prompt structure for the agent-loop classification prompt. These tests pin the schema
validation (category coverage enforced, orphan blocks warned) and the committed file
fallbacks under `prompts/triage/`.
"""

import warnings

import pytest
from pydantic import ValidationError

from app.settings.answer import FilePromptConfig, LangfusePromptConfig, StringPromptConfig
from app.settings.langfuse import LangfusePrompt
from app.settings.triage import (
    Action,
    ActionTypes,
    Category,
    StringTriagePrompts,
    TriagePromptBlocks,
    TriageSettings,
)
from app.utils.paths import get_prompts_dir
from app.utils.prompts import resolve_prompt_config

CATEGORY_NAMES = [
    "Rückerstattung",
    "Fragen",
    "Anfragen Bearbeitungsstand",
    "Terminanfragen",
    "Änderung Antrag",
    "Zuordnung nicht möglich",
]

KNOWLEDGE_PROMPTS_SKIP_REASON = (
    "Triage knowledge prompts are local-only (not committed); "
    "obtain them from Langfuse or out-of-band to run this test."
)


def _knowledge_prompts_present() -> bool:
    """Whether the local-only triage knowledge prompt files exist on disk."""
    triage_dir = get_prompts_dir() / "triage"
    category_files = (triage_dir / "categories" / f"{name}.prompt.md" for name in CATEGORY_NAMES)
    return all(path.exists() for path in [triage_dir / "policy.prompt.md", *category_files])


def _file_blocks() -> TriagePromptBlocks:
    """Build block sources pointing at the committed file fallbacks."""
    triage_dir = get_prompts_dir() / "triage"
    return TriagePromptBlocks(
        policy=FilePromptConfig(prompt=triage_dir / "policy.prompt.md"),
        examples=FilePromptConfig(prompt=triage_dir / "examples.prompt.md"),
        category_blocks={
            name: FilePromptConfig(prompt=triage_dir / "categories" / f"{name}.prompt.md") for name in CATEGORY_NAMES
        },
    )


def _build_triage_settings(
    categories: list[str],
    prompt_blocks: TriagePromptBlocks | None = None,
) -> TriageSettings:
    """Build a minimal valid TriageSettings with optional prompt blocks."""
    return TriageSettings(
        categories=[Category(name=name) for name in categories],
        no_category_name=categories[0],
        actions=[Action(name="no_action", description="No action", type=ActionTypes.NoAction)],
        no_action_name="no_action",
        action_rules=[],
        prompts=StringTriagePrompts(),
        prompt_blocks=prompt_blocks,
    )


def test_prompt_blocks_without_configuration_is_valid() -> None:
    """Legacy configurations without prompt_blocks stay valid and warning-free."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        settings = _build_triage_settings(categories=["Fragen"])
    assert settings.prompt_blocks is None


@pytest.mark.skipif(not _knowledge_prompts_present(), reason=KNOWLEDGE_PROMPTS_SKIP_REASON)
def test_prompt_blocks_covering_all_categories_validate() -> None:
    """Full category coverage validates, and the committed file fallbacks exist."""
    settings = _build_triage_settings(categories=CATEGORY_NAMES, prompt_blocks=_file_blocks())
    assert settings.prompt_blocks is not None
    assert set(settings.prompt_blocks.category_blocks) == set(CATEGORY_NAMES)


@pytest.mark.skipif(not _knowledge_prompts_present(), reason=KNOWLEDGE_PROMPTS_SKIP_REASON)
def test_prompt_block_files_have_content() -> None:
    """Every committed block file resolves to non-empty content with its category named."""
    blocks = _file_blocks()
    resolved_policy = resolve_prompt_config(blocks.policy)
    assert "Zentrale Regel" in resolved_policy.content
    assert resolved_policy.version is None

    resolved_examples = resolve_prompt_config(blocks.examples)
    if not resolved_examples.content:
        pytest.skip("examples.prompt.md is committed empty; content pending data-protection review")
    assert "Beispiel" in resolved_examples.content

    for name, source in blocks.category_blocks.items():
        resolved = resolve_prompt_config(source)
        assert resolved.content, f"Category block for {name!r} is empty"
        assert name in resolved.content, f"Category block for {name!r} does not mention its category"


@pytest.mark.skipif(not _knowledge_prompts_present(), reason=KNOWLEDGE_PROMPTS_SKIP_REASON)
def test_prompt_blocks_missing_category_block_raises() -> None:
    """Every configured category requires a matching category block."""
    blocks = _file_blocks()
    del blocks.category_blocks["Terminanfragen"]
    with pytest.raises(ValidationError, match="missing blocks for categories") as exc_info:
        _build_triage_settings(categories=CATEGORY_NAMES, prompt_blocks=blocks)
    assert "Terminanfragen" in str(exc_info.value)


@pytest.mark.skipif(not _knowledge_prompts_present(), reason=KNOWLEDGE_PROMPTS_SKIP_REASON)
def test_prompt_blocks_orphan_block_warns() -> None:
    """Category blocks without a matching configured category are ignored with a warning."""
    blocks = _file_blocks()
    blocks.category_blocks["Nicht konfiguriert"] = StringPromptConfig(prompt="Orphan block")
    with pytest.warns(UserWarning, match="orphans are ignored"):
        _build_triage_settings(categories=CATEGORY_NAMES, prompt_blocks=blocks)


def test_resolve_prompt_config_string_source() -> None:
    """String sources resolve to their raw content without a version."""
    resolved = resolve_prompt_config(StringPromptConfig(prompt="Inline policy"))
    assert resolved.content == "Inline policy"
    assert resolved.version is None
    assert resolved.langfuse_prompt is None


@pytest.mark.skipif(not _knowledge_prompts_present(), reason=KNOWLEDGE_PROMPTS_SKIP_REASON)
def test_resolve_prompt_config_file_source() -> None:
    """File sources resolve to the loaded file content without a version."""
    source = FilePromptConfig(prompt=get_prompts_dir() / "triage" / "policy.prompt.md")
    resolved = resolve_prompt_config(source)
    assert "Routing task" in resolved.content
    assert resolved.version is None
    assert resolved.langfuse_prompt is None


def test_resolve_prompt_config_langfuse_source() -> None:
    """Langfuse sources are fetched via the client and carry version and reference."""

    class _StubLangfuseClient:
        """Minimal Langfuse client stub matching get_prompt_with_reference."""

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def get_prompt_with_reference(
            self, *, prompt_name: str, prompt_label: str, prompt_version: int | None
        ) -> tuple[str, int | None, object]:
            self.calls.append({"name": prompt_name, "label": prompt_label, "version": prompt_version})
            return "fetched block", 7, object()

    client = _StubLangfuseClient()
    source = LangfusePromptConfig(prompt=LangfusePrompt(name="usecase/policy", label="production"))
    resolved = resolve_prompt_config(source, langfuse_client=client)  # ty: ignore
    assert resolved.content == "fetched block"
    assert resolved.version == 7
    assert resolved.langfuse_prompt is not None
    assert client.calls == [{"name": "usecase/policy", "label": "production", "version": None}]
