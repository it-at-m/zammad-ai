"""Unit tests for the legacy routing prompt assembler."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agent.prompts import LegacyRoutingPromptAssembler
from app.errors import TriageError
from app.observe.langfuse import LangfuseError
from app.settings import AnswerSettings, TriageSettings, ZammadAISettings
from app.settings.langfuse import LangfusePrompt
from app.settings.triage import (
    Category,
    FileTriagePrompts,
    LangfuseTriagePrompts,
    StringTriagePrompts,
)


class ScriptedLangfuseClient:
    """Test double resolving Langfuse prompts from a scripted mapping."""

    def __init__(self, prompts: dict[str, tuple[str, int]], fail_on: str | None = None) -> None:
        """Initialize the fake with scripted prompts and an optional failing prompt name.

        Parameters:
            prompts (dict[str, tuple[str, int]]): Langfuse prompt name to text and version.
            fail_on (str | None): Langfuse prompt name that raises a scripted failure.
        """
        self.prompts = prompts
        self.fail_on = fail_on
        self.reference: object | None = None

    def get_prompt(
        self,
        *,
        prompt_name: str,
        prompt_label: str = "production",
        prompt_version: int | None = None,
    ) -> tuple[str, int]:
        """Return the scripted text and version for the prompt name."""
        del prompt_label, prompt_version
        if prompt_name == self.fail_on:
            raise LangfuseError(f"scripted failure for {prompt_name}")
        return self.prompts[prompt_name]

    def get_prompt_with_reference(
        self,
        *,
        prompt_name: str,
        prompt_label: str = "production",
        prompt_version: int | None = None,
    ) -> tuple[str, int, object]:
        """Return the scripted text, version, and a sentinel prompt reference."""
        del prompt_label, prompt_version
        if prompt_name == self.fail_on:
            raise LangfuseError(f"scripted failure for {prompt_name}")
        text, version = self.prompts[prompt_name]
        self.reference = SimpleNamespace(name=prompt_name)
        return text, version, self.reference


def make_settings(prompts: object) -> ZammadAISettings:
    """Build minimal settings carrying the given triage prompt source."""
    return ZammadAISettings.model_construct(
        triage=TriageSettings.model_construct(
            categories=[Category(name="Unknown"), Category(name="General")],
            no_category_name="Unknown",
            no_action_name="No Action",
            prompts=prompts,
        ),
        answer=AnswerSettings(ai_answer_disclaimer=""),
    )


def test_assemble_requires_triage_settings() -> None:
    """The assembler rejects settings without triage configuration."""
    with pytest.raises(ValueError, match="Triage settings are required"):
        LegacyRoutingPromptAssembler(ZammadAISettings.model_construct(triage=None))


def test_assemble_rejects_unknown_prompt_source() -> None:
    """The assembler rejects prompt source types outside the configured union."""
    settings = make_settings(object())

    with pytest.raises(ValueError, match="Invalid type for triage prompts"):
        LegacyRoutingPromptAssembler(settings)


def test_assemble_string_source_composes_legacy_payload() -> None:
    """The string source feeds the chain variables and renders the legacy system prompt."""
    settings = make_settings(
        StringTriagePrompts(
            prompt_map={
                "categories": "CATEGORIES-TEXT",
                "examples": "EXAMPLES-TEXT",
                "role": "ROLE-TEXT",
            }
        )
    )

    prompts = LegacyRoutingPromptAssembler(settings).assemble()

    assert prompts.role_description == "ROLE-TEXT"
    assert prompts.categories_prompt == "CATEGORIES-TEXT"
    assert prompts.examples == "EXAMPLES-TEXT"
    assert prompts.langfuse_prompt is None
    assert prompts.prompt_versions == {}
    assert "**Unknown** (auto_publish: false)" in prompts.system_prompt
    assert "**General** (auto_publish: false)" in prompts.system_prompt
    assert 'categorize as "Unknown"' in prompts.system_prompt
    assert "{role_description}" in prompts.system_prompt


def test_assemble_file_source_loads_prompt_files(tmp_path: Path) -> None:
    """The file source loads prompt texts and strips YAML frontmatter."""
    role_file = tmp_path / "role.prompt.md"
    role_file.write_text("---\nversion: 1\n---\nFILE-ROLE", encoding="utf-8")
    categories_file = tmp_path / "categories.prompt.md"
    categories_file.write_text("FILE-CATEGORIES", encoding="utf-8")
    examples_file = tmp_path / "examples.prompt.md"
    examples_file.write_text("FILE-EXAMPLES", encoding="utf-8")
    settings = make_settings(
        FileTriagePrompts(
            prompt_map={
                "categories": categories_file,
                "examples": examples_file,
                "role": role_file,
            }
        )
    )

    prompts = LegacyRoutingPromptAssembler(settings).assemble()

    assert prompts.role_description == "FILE-ROLE"
    assert prompts.categories_prompt == "FILE-CATEGORIES"
    assert prompts.examples == "FILE-EXAMPLES"
    assert prompts.langfuse_prompt is None
    assert prompts.prompt_versions == {}


def test_assemble_langfuse_source_links_reference_and_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Langfuse source resolves all prompts and links the categories reference."""
    scripted = ScriptedLangfuseClient(
        {
            "uc/categories": ("LF-CATEGORIES", 3),
            "uc/examples": ("LF-EXAMPLES", 2),
            "uc/role": ("LF-ROLE", 5),
        }
    )
    monkeypatch.setattr("app.observe.LangfuseClient", lambda: scripted)
    settings = make_settings(
        LangfuseTriagePrompts(
            prompt_map={
                "categories": LangfusePrompt(name="uc/categories"),
                "examples": LangfusePrompt(name="uc/examples"),
                "role": LangfusePrompt(name="uc/role"),
            }
        )
    )

    prompts = LegacyRoutingPromptAssembler(settings).assemble()

    assert prompts.role_description == "LF-ROLE"
    assert prompts.categories_prompt == "LF-CATEGORIES"
    assert prompts.examples == "LF-EXAMPLES"
    assert prompts.langfuse_prompt is scripted.reference
    assert prompts.prompt_versions == {"uc/categories": 3, "uc/examples": 2, "uc/role": 5}


def test_assemble_langfuse_failure_raises_triage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Langfuse resolution failure raises the legacy triage initialization error."""
    scripted = ScriptedLangfuseClient({}, fail_on="uc/categories")
    monkeypatch.setattr("app.observe.LangfuseClient", lambda: scripted)
    settings = make_settings(
        LangfuseTriagePrompts(
            prompt_map={
                "categories": LangfusePrompt(name="uc/categories"),
                "examples": LangfusePrompt(name="uc/examples"),
                "role": LangfusePrompt(name="uc/role"),
            }
        )
    )

    with pytest.raises(TriageError, match="Langfuse prompt retrieval error") as exc_info:
        LegacyRoutingPromptAssembler(settings)

    assert isinstance(exc_info.value.__cause__, LangfuseError)
