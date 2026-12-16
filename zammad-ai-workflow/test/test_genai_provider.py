"""Tests for the genai provider helpers.

These tests create fake langchain provider modules and ensure the
helper `get_chat_model` constructs the expected chat model objects
and passes through configuration like reasoning effort.
"""

from __future__ import annotations

import importlib
import sys
import types

from app.settings.genai import GenAIAnthropicSettings, GenAIOpenAISettings, ThinkingConfig


def _make_fake_module(name: str, class_name: str):
    m = types.ModuleType(name)

    class FakeChat:
        def __init__(self, *args, **kwargs):
            # record construction args for assertions
            self._init_args = args
            self._init_kwargs = kwargs

    setattr(m, class_name, FakeChat)
    return m


def _load_provider_with_fake_dependency(monkeypatch, module_name: str, class_name: str):
    fake_mod = _make_fake_module(module_name, class_name)
    monkeypatch.setitem(sys.modules, module_name, fake_mod)

    import app.utils.genai_provider as provider

    return importlib.reload(provider)


def test_get_chat_model_openai(monkeypatch):
    """Ensure an OpenAI chat model is constructed with expected kwargs."""
    provider = _load_provider_with_fake_dependency(monkeypatch, "langchain_openai", "ChatOpenAI")

    settings = GenAIOpenAISettings(
        chat_model="gpt-test",
        max_tokens=1234,
        timeout=42,
        answer_reasoning_effort="medium",
        http_socket_options=[{"family": 0}],
        use_responses_api=True,
    )

    model = provider.get_chat_model(settings, "answer")
    assert model._init_kwargs["model"] == "gpt-test"
    assert model._init_kwargs["reasoning_effort"] == "medium"
    assert model._init_kwargs["http_socket_options"] == [{"family": 0}]
    assert model._init_kwargs["use_responses_api"] is True
    assert model._init_kwargs["max_tokens"] == 1234
    assert model._init_kwargs["timeout"] == 42

    sys.modules.pop("app.utils.genai_provider", None)


def test_get_chat_model_format_inherits_answer_reasoning(monkeypatch):
    """An unset format reasoning effort inherits the answer effort (legacy behavior)."""
    provider = _load_provider_with_fake_dependency(monkeypatch, "langchain_openai", "ChatOpenAI")

    settings = GenAIOpenAISettings(chat_model="gpt-test", answer_reasoning_effort="medium")
    model = provider.get_chat_model(settings, "format")

    assert model._init_kwargs["model"] == "gpt-test"
    assert model._init_kwargs["reasoning_effort"] == "medium"

    sys.modules.pop("app.utils.genai_provider", None)


def test_get_chat_model_format_overrides_reasoning_and_model(monkeypatch):
    """Explicit format settings override the inherited answer configuration."""
    provider = _load_provider_with_fake_dependency(monkeypatch, "langchain_openai", "ChatOpenAI")

    settings = GenAIOpenAISettings(
        chat_model="gpt-test",
        answer_model="gpt-answer",
        format_model="gpt-format",
        answer_reasoning_effort="medium",
        format_reasoning_effort="minimal",
        format_temperature=0.5,
    )
    model = provider.get_chat_model(settings, "format")

    assert model._init_kwargs["model"] == "gpt-format"
    assert model._init_kwargs["reasoning_effort"] == "minimal"
    assert model._init_kwargs["temperature"] == 0.5

    sys.modules.pop("app.utils.genai_provider", None)


def test_get_chat_model_format_falls_back_to_answer_model(monkeypatch):
    """Without a format model, the answer model is used before the chat model."""
    provider = _load_provider_with_fake_dependency(monkeypatch, "langchain_openai", "ChatOpenAI")

    settings = GenAIOpenAISettings(chat_model="gpt-test", answer_model="gpt-answer")
    model = provider.get_chat_model(settings, "format")

    assert model._init_kwargs["model"] == "gpt-answer"

    sys.modules.pop("app.utils.genai_provider", None)


def test_get_chat_model_format_reasoning_none_passthrough(monkeypatch):
    """The GLM 'none' effort (thinking switched off) is passed through unchanged."""
    provider = _load_provider_with_fake_dependency(monkeypatch, "langchain_openai", "ChatOpenAI")

    settings = GenAIOpenAISettings(chat_model="gpt-test", format_reasoning_effort="none")
    model = provider.get_chat_model(settings, "format")

    assert model._init_kwargs["reasoning_effort"] == "none"

    sys.modules.pop("app.utils.genai_provider", None)


def test_get_chat_model_anthropic(monkeypatch):
    """Ensure an Anthropic chat model is constructed and reasoning maps to kwargs."""
    provider = _load_provider_with_fake_dependency(monkeypatch, "langchain_anthropic", "ChatAnthropic")

    settings_with_reasoning = GenAIAnthropicSettings(
        chat_model="claude-test",
        answer_thinking=ThinkingConfig(budget_tokens=1024),
        answer_effort="high",
        timeout=42,
    )
    model = provider.get_chat_model(settings_with_reasoning, "answer")

    assert model._init_kwargs["model_name"] == "claude-test"
    assert model._init_kwargs["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert model._init_kwargs["effort"] == "high"
    assert model._init_kwargs["max_tokens"] == 8192
    assert model._init_kwargs["timeout"] == 42

    sys.modules.pop("app.utils.genai_provider", None)
