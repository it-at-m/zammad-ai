"""Tests for the GenAI handler categorization chain selection."""

from typing import Any, cast

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from app.models.triage import CategorizationResult
from app.settings import GenAIOpenAISettings
from app.triage.genai_handler import GenAIHandler


class FakeChatModel(GenericFakeChatModel):
    """Fake chat model that ignores tool binding."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeChatModel":
        """Return the model itself; tool binding is irrelevant for these tests."""
        del tools, kwargs
        return self


def build_handler(monkeypatch: pytest.MonkeyPatch) -> tuple[GenAIHandler, list[tuple[str, Any]]]:
    """Build a GenAIHandler with a fake chat model and a spy recording every built chain prompt.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixture used to patch the chat model factory and
            `_build_chain` with recording spies.

    Returns:
        tuple[GenAIHandler, list[tuple[str, Any]]]: The handler built from the legacy configured
            triage template, and the (prompt, langfuse_prompt) tuples passed to `_build_chain`.
    """
    monkeypatch.setattr(
        "app.triage.genai_handler.get_chat_model",
        lambda *args, **kwargs: FakeChatModel(messages=iter([])),
    )
    built: list[tuple[str, Any]] = []
    original = GenAIHandler._build_chain

    def spy(self: GenAIHandler, *, prompt: str, output_schema: Any, langfuse_prompt: Any = None) -> Any:
        built.append((prompt, langfuse_prompt))
        return original(self, prompt=prompt, output_schema=output_schema, langfuse_prompt=langfuse_prompt)

    monkeypatch.setattr(GenAIHandler, "_build_chain", spy)

    handler = GenAIHandler(
        genai_settings=GenAIOpenAISettings(),
        prompts={"triage": "legacy template", "days_since_request": "d", "processing_id": "p"},
    )
    return handler, built


@pytest.mark.asyncio
async def test_categorize_ticket_uses_assembled_system_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """An assembled system_prompt override builds and caches a chain from that prompt."""
    handler, built = build_handler(monkeypatch)
    used: list[Any] = []

    async def fake_invoke(
        *, structured_agent: Any, input: dict[str, Any], config: dict[str, Any], expected_type: Any
    ) -> CategorizationResult:
        """Record the invoked chain and return a canned categorization result."""
        del input, config, expected_type
        used.append(structured_agent)
        return CategorizationResult(category=None, reasoning="r", confidence=0.0)

    monkeypatch.setattr(handler, "_ainvoke_structured_agent", fake_invoke)

    await handler.categorize_ticket(
        message="m",
        role_description="r",
        categories=[],
        categories_prompt="c",
        examples="e",
        session_id="s",
        system_prompt="assembled routing policy",
    )
    await handler.categorize_ticket(
        message="m",
        role_description="r",
        categories=[],
        categories_prompt="c",
        examples="e",
        session_id="s",
        system_prompt="assembled routing policy",
    )
    await handler.categorize_ticket(
        message="m",
        role_description="r",
        categories=[],
        categories_prompt="c",
        examples="e",
        session_id="s",
    )

    # The configured chains are built once at init; the override once on first use, then cached.
    assert built[0] == ("legacy template", None)
    assert built[-1] == ("assembled routing policy", None)
    assert sum(1 for prompt, _ in built if prompt == "assembled routing policy") == 1
    assert used[0] is not handler._categorization_chain
    assert used[1] is used[0]
    assert used[2] is handler._categorization_chain


def test_build_runnable_config_depends_on_injected_langfuse_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an injected client the config is untraced; with one it carries the client's callbacks."""
    handler, _ = build_handler(monkeypatch)

    session_id, untraced_config = handler._build_runnable_config(session_id="s", run_name="categorize_ticket")
    assert session_id == "s"
    assert "callbacks" not in untraced_config

    class _FakeClient:
        """Minimal Langfuse client stub matching build_config."""

        tags: list[str] = ["usecase"]

        def build_config(self, *, session_id: str, run_name: str | None = None) -> dict[str, Any]:
            return {"callbacks": ["cb"], "run_name": run_name}

    handler.langfuse_client = cast(Any, _FakeClient())
    _, traced_config = handler._build_runnable_config(session_id="s", run_name="categorize_ticket")
    assert traced_config["callbacks"] == ["cb"]
