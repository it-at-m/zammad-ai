"""Tests for the routing prompt assembler (`app.agent.prompts`).

The legacy composition path must reproduce the `TriageService` prompt setup
behavior-neutrally (verified by direct comparison against a real service
instance); the block-based path composes the policy, per-category, and examples
blocks from the committed file fallbacks.
"""

from types import SimpleNamespace

import pytest

import app.triage.triage as triage_module
from app.agent.prompts import ConfiguredRoutingPromptAssembler
from app.settings import ZammadAISettings
from app.settings.answer import FilePromptConfig
from app.settings.triage import (
    Action,
    ActionTypes,
    Category,
    StringTriagePrompts,
    TriagePromptBlocks,
    TriageSettings,
)
from app.utils.paths import get_prompts_dir
from app.utils.prompts import load_prompt
from test.fakes import FakeZammadClient, FakeZammadConnectionError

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


def _block_settings(settings_factory) -> ZammadAISettings:
    """Build settings with the block-based prompt structure configured."""
    triage = TriageSettings(
        categories=[Category(name=name) for name in CATEGORY_NAMES],
        no_category_name="Zuordnung nicht möglich",
        actions=[Action(name="no_action", description="No action", type=ActionTypes.NoAction)],
        no_action_name="no_action",
        action_rules=[],
        prompts=StringTriagePrompts(),
        prompt_blocks=_file_blocks(),
    )
    return settings_factory().model_copy(update={"triage": triage}, deep=True)


@pytest.fixture
def captured_triage_prompts(monkeypatch: pytest.MonkeyPatch, settings_factory, fake_zammad_client: FakeZammadClient):
    """Construct a TriageService whose GenAI handler fake captures the prompt payload.

    Returns:
        tuple: The TriageService instance, the captured `genai_prompts` dict passed
        to the handler, and the settings used to construct the service.
    """
    captured: dict[str, str] = {}

    def _capture_handler(*args, **kwargs):
        captured.update(kwargs.get("prompts") or {})
        return SimpleNamespace()

    monkeypatch.setattr(triage_module, "GenAIHandler", _capture_handler)
    monkeypatch.setattr(triage_module, "ZammadAPIClient", lambda *args, **kwargs: fake_zammad_client)
    monkeypatch.setattr(triage_module, "ZammadConnectionError", FakeZammadConnectionError)
    settings = settings_factory()
    service = triage_module.TriageService(settings=settings)
    return service, captured, settings


def test_legacy_composition_matches_triage_service(captured_triage_prompts) -> None:
    """The legacy assembler path must reproduce the TriageService prompt setup exactly."""
    service, captured, settings = captured_triage_prompts
    prompts = ConfiguredRoutingPromptAssembler(settings).assemble()

    assert prompts.system_prompt == captured["triage"]
    # The legacy handler payload carries (content, version) tuples for the chain
    # variables; the assembler provides the unpacked content strings the route
    # tool's `TicketCategorizer` protocol expects.
    assert prompts.role_description == captured["role"][0]
    assert prompts.categories_prompt == captured["categories"][0]
    assert prompts.examples == captured["examples"][0]
    assert prompts.prompt_versions == service.get_prompt_versions()
    assert prompts.langfuse_prompt is None


def test_assemble_returns_cached_payload(captured_triage_prompts) -> None:
    """`assemble()` is a cheap lookup returning the same immutable payload."""
    _, _, settings = captured_triage_prompts
    assembler = ConfiguredRoutingPromptAssembler(settings)
    assert assembler.assemble() is assembler.assemble()


@pytest.mark.skipif(not _knowledge_prompts_present(), reason=KNOWLEDGE_PROMPTS_SKIP_REASON)
def test_block_composition_from_file_fallbacks(settings_factory) -> None:
    """The block path composes policy, ordered category blocks, and examples."""
    settings = _block_settings(settings_factory)
    prompts = ConfiguredRoutingPromptAssembler(settings).assemble()

    # System prompt: policy first, then the scaffold sections; Jinja fully rendered.
    assert prompts.system_prompt.startswith("You are an intelligent triage assistant")
    assert "Zentrale Regel" in prompts.system_prompt
    assert "<categories>" in prompts.system_prompt
    assert "<examples>" in prompts.system_prompt
    assert "<validation>" in prompts.system_prompt
    assert "{%" not in prompts.system_prompt
    assert "{{ no_category_name }}" not in prompts.system_prompt
    assert 'ALWAYS categorize as "Zuordnung nicht möglich"' in prompts.system_prompt
    assert "- **Fragen** (auto_publish: false)" in prompts.system_prompt
    # The raw-block JSON example survives Jinja as an escaped brace pair for the chain.
    assert '{{"name": "Fragen"}}' in prompts.system_prompt

    assert prompts.role_description == ""
    positions = [prompts.categories_prompt.index(f'# Kategorie "{name}"') for name in CATEGORY_NAMES]
    assert positions == sorted(positions)
    assert prompts.examples == load_prompt(get_prompts_dir() / "triage" / "examples.prompt.md")

    assert set(prompts.prompt_versions) == {"policy", "examples", *CATEGORY_NAMES}
    assert all(version is None for version in prompts.prompt_versions.values())
    assert prompts.langfuse_prompt is None


@pytest.mark.skipif(not _knowledge_prompts_present(), reason=KNOWLEDGE_PROMPTS_SKIP_REASON)
def test_block_layout_takes_precedence_over_legacy(settings_factory) -> None:
    """When prompt_blocks is configured, the assembler ignores the legacy prompt map."""
    settings = _block_settings(settings_factory)
    prompts = ConfiguredRoutingPromptAssembler(settings).assemble()
    # The legacy string prompts of the base settings do not contain the policy marker.
    assert "Zentrale Regel" in prompts.system_prompt


@pytest.mark.skipif(not _knowledge_prompts_present(), reason=KNOWLEDGE_PROMPTS_SKIP_REASON)
def test_block_composition_missing_category_block_raises(settings_factory) -> None:
    """A configured category without a block fails fast at assembler initialization."""
    settings = _block_settings(settings_factory)
    assert settings.triage is not None
    assert settings.triage.prompt_blocks is not None
    del settings.triage.prompt_blocks.category_blocks["Terminanfragen"]

    with pytest.raises(ValueError, match="missing for configured categories"):
        ConfiguredRoutingPromptAssembler(settings)
