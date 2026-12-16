"""Tests for answer service metrics behavior."""

import json
import logging
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from langchain.messages import HumanMessage

from app.answer import service as answer_module
from app.answer.judge import JudgeHandler, JudgeResult
from app.answer.service import AnswerService
from app.models.answer import AnswerCandidate, AnswerResult, DocumentDict, NoAnswerPossible
from app.settings import ZammadAISettings
from app.settings.answer import JudgeSettings, LangfusePromptConfig, StringPromptConfig
from app.settings.langfuse import LangfusePrompt

VALID_RESPONSE = (
    "Dies ist eine ausreichend lange Testantwort fuer die Antwortgenerierung. "
    "Sie enthaelt genug Inhalt, um die konfigurierte Mindestlaenge des "
    "AnswerCandidate-Modells zu erfuellen und bleibt fuer die Assertions stabil."
)
REPAIRED_RESPONSE = (
    "Dies ist eine ausreichend lange reparierte Testantwort fuer die Antwortgenerierung. "
    "Sie enthaelt genug Inhalt, um die konfigurierte Mindestlaenge des "
    "AnswerCandidate-Modells zu erfuellen und bleibt fuer die Assertions stabil."
)


class FakePromptTemplate:
    """Minimal prompt template fake used by answer service tests."""

    def format(self, *, user_text: str, category: str) -> str:
        """Format deterministic prompt content for assertions."""
        return f"category={category}; user_text={user_text}"


class FakeLangfuseClient:
    """Minimal Langfuse client fake for session/config handling."""

    def __init__(self) -> None:
        """Initialize fake prompt tracking state."""
        self.current_trace_id = "trace-id"
        self.last_langfuse_prompt: object | None = None
        self.last_prompt_version: int | None = None
        self.langfuse = SimpleNamespace(get_current_trace_id=lambda: self.current_trace_id)
        self.langfuse_handler = SimpleNamespace(last_trace_id="stale-trace-id")

    def generate_session_id(self) -> str:
        """Return a deterministic session id."""
        return "session-id"

    def build_config(
        self,
        session_id: str | None = None,
        langfuse_prompt: object | None = None,
        prompt_version: int | None = None,
        run_name: str | None = None,
    ) -> dict:
        """Return a deterministic config payload for LangChain invocation."""
        self.last_langfuse_prompt = langfuse_prompt
        self.last_prompt_version = prompt_version
        self.last_run_name = run_name
        return {"session_id": session_id, "run_name": run_name}


class FakeJudgeHandler:
    """Fake judge handler for testing answer service judge behavior."""

    def __init__(self) -> None:
        """Initialize fake judge handler with no judge result."""
        self.judge_result: JudgeResult | None = None

    async def judge_answer(self, **_kwargs) -> JudgeResult:
        """Return a judge result for testing answer service judge behavior.

        Returns the pre-configured judge result, or a passing result if none is set.

        Returns:
        -------
        JudgeResult
            The judge result for evaluation.
        """
        if self.judge_result is None:
            return JudgeResult(
                passed=True,
                reasoning="pass",
            )
        return self.judge_result


def _get_answer_runs_in_progress_value() -> float:
    for metric in answer_module.ANSWER_RUNS_IN_PROGRESS.collect():
        for sample in metric.samples:
            if sample.name == "zammad_ai_answer_runs_in_progress":
                return sample.value
    raise AssertionError("answer runs in-progress gauge sample not found")


def _build_answer_service(
    ainvoke: Callable[..., Awaitable[dict]],
    settings_factory: Callable[..., ZammadAISettings],
    disclaimer: str = "",
) -> AnswerService:
    service = AnswerService.__new__(AnswerService)
    service.settings = settings_factory()
    service.settings.answer.ai_answer_disclaimer = disclaimer
    cast(Any, service).langfuse_tags = [service.settings.usecase.name]
    cast(Any, service).langfuse_client = FakeLangfuseClient()
    cast(Any, service).user_message_template = FakePromptTemplate()
    service.agent = AsyncMock()
    service.agent.ainvoke = ainvoke
    cast(Any, service).agent_context = object()
    cast(Any, service).judge_handler = None
    cast(Any, service).judge_settings = None
    return service


@pytest.mark.asyncio
async def test_generate_answer_in_progress_gauge_returns_to_baseline_on_success(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Gauge value should return to baseline after a successful answer run."""
    baseline = _get_answer_runs_in_progress_value()

    async def _ainvoke(*_args, **_kwargs) -> dict:
        return {
            "structured_response": AnswerCandidate(
                response=VALID_RESPONSE,
                documents=[],
                auto_publish=True,
            )
        }

    service = _build_answer_service(ainvoke=_ainvoke, settings_factory=settings_factory)
    service.agent_langfuse_prompt = object()  # ty: ignore

    result = await service.generate_answer(user_text="hello", category="general")

    assert result.trace_id == "trace-id"
    assert _get_answer_runs_in_progress_value() == baseline
    assert getattr(service.langfuse_client, "last_langfuse_prompt") is service.agent_langfuse_prompt


@pytest.mark.asyncio
async def test_generate_answer_in_progress_gauge_increments_while_running(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Gauge should be incremented while answer generation is in progress."""
    baseline = _get_answer_runs_in_progress_value()
    expected = baseline + 1

    async def _ainvoke(*_args, **_kwargs) -> dict:
        assert _get_answer_runs_in_progress_value() == expected
        return {
            "structured_response": AnswerCandidate(
                response=VALID_RESPONSE,
                documents=[],
                auto_publish=True,
            )
        }

    service = _build_answer_service(ainvoke=_ainvoke, settings_factory=settings_factory)

    result = await service.generate_answer(user_text="hello", category="general")

    assert result.trace_id == "trace-id"
    assert _get_answer_runs_in_progress_value() == baseline


@pytest.mark.asyncio
async def test_generate_answer_runs_judge_and_returns_passed_answer() -> None:
    """Service should run judge and return answer when judge passes."""

    async def _ainvoke(*_args, **_kwargs) -> dict:
        return {
            "structured_response": AnswerCandidate(
                response=VALID_RESPONSE,
                documents=[DocumentDict(title="Source", url="https://example.com")],
                auto_publish=True,
            )
        }

    service = _build_answer_service(ainvoke=_ainvoke, settings_factory=ZammadAISettings)
    setattr(service, "judge_handler", FakeJudgeHandler())
    service.judge_settings = JudgeSettings(
        enabled=True,
        prompt=StringPromptConfig(prompt="Judge the answer."),
        repair_prompt=StringPromptConfig(prompt="Repair: {repair_instructions}"),
        max_repairs=1,
    )

    result = await service.generate_answer(user_text="hello", category="general")

    assert isinstance(result, AnswerResult)
    assert isinstance(result.response, AnswerCandidate)
    assert result.response.response == VALID_RESPONSE
    assert result.trace_id == "trace-id"


@pytest.mark.asyncio
async def test_generate_answer_prepends_ai_answer_disclaimer(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """Successful answers should start with the configured AI answer disclaimer."""
    disclaimer = (
        "Hinweis: Diese Antwort wurde mit Unterstützung von Künstlicher Intelligenz (KI) "
        "erstellt und kann Fehler enthalten."
    )

    async def _ainvoke(*_args, **_kwargs) -> dict:
        return {
            "structured_response": AnswerCandidate(
                response=VALID_RESPONSE,
                documents=[],
                auto_publish=True,
            )
        }

    service = _build_answer_service(ainvoke=_ainvoke, settings_factory=settings_factory, disclaimer=disclaimer)

    result = await service.generate_answer(user_text="hello", category="general")

    assert isinstance(result, AnswerResult)
    assert isinstance(result.response, AnswerCandidate)
    assert result.response.response == f"{disclaimer}\n\n{VALID_RESPONSE}"


@pytest.mark.asyncio
async def test_generate_answer_does_not_prepend_disclaimer_to_no_answer(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """NoAnswerPossible responses should not receive the AI answer disclaimer."""
    reasoning = (
        "Die verfügbaren Informationen reichen nicht aus, um eine belastbare Antwort zu geben. "
        "Es liegen keine passenden Dokumente oder Quellen fuer die Anfrage des Nutzers vor."
    )

    async def _ainvoke(*_args, **_kwargs) -> dict:
        return {"structured_response": NoAnswerPossible(reasoning=reasoning)}

    service = _build_answer_service(
        ainvoke=_ainvoke,
        settings_factory=settings_factory,
        disclaimer="Hinweis: KI-generiert.",
    )

    result = await service.generate_answer(user_text="hello", category="general")

    assert isinstance(result, AnswerResult)
    assert isinstance(result.response, NoAnswerPossible)
    assert result.response.reasoning == reasoning


@pytest.mark.asyncio
async def test_resolve_prompt_uses_explicit_langfuse_version() -> None:
    """Langfuse prompt configs should pass an explicit version to the client."""

    class _FakeLangfuseClient(FakeLangfuseClient):
        def get_prompt_with_reference(
            self,
            *,
            prompt_name: str,
            prompt_label: str = "production",
            prompt_version: int | None = None,
        ) -> tuple[str, int, object]:
            self.last_prompt_version = prompt_version
            del prompt_name, prompt_label
            return "Resolved prompt", 7, object()

    async def _ainvoke(*_args, **_kwargs) -> dict:
        return {}

    service = _build_answer_service(ainvoke=_ainvoke, settings_factory=ZammadAISettings)
    fake_langfuse_client = _FakeLangfuseClient()
    cast(Any, service).langfuse_client = fake_langfuse_client

    template, version, prompt_ref = service._resolve_prompt(
        prompt_config=LangfusePromptConfig(prompt=LangfusePrompt(name="answer/agent", label="latest", version=17)),
        prompt_source_name="agent system prompt",
    )

    assert template == "Resolved prompt"
    assert version == 7
    assert prompt_ref is not None
    assert fake_langfuse_client.last_prompt_version == 17


@pytest.mark.asyncio
async def test_generate_answer_repairs_when_judge_fails() -> None:
    """Service should repair answer when judge fails and return repaired response."""
    calls: list[list[str]] = []

    async def _ainvoke(*_args, **kwargs) -> dict:
        messages = kwargs["input"]["messages"]
        calls.append([message.content for message in messages])
        if len(calls) == 1:
            return {
                "structured_response": AnswerCandidate(
                    response=VALID_RESPONSE,
                    documents=[DocumentDict(title="Source", url="https://example.com")],
                    auto_publish=True,
                )
            }
        return {
            "structured_response": AnswerCandidate(
                response=REPAIRED_RESPONSE,
                documents=[DocumentDict(title="Source", url="https://example.com")],
                auto_publish=True,
            )
        }

    service = _build_answer_service(ainvoke=_ainvoke, settings_factory=ZammadAISettings)
    judge_handler = FakeJudgeHandler()
    judge_handler.judge_result = JudgeResult(
        passed=False,
        reasoning="not grounded",
        repair_instructions="add direct support from documents",
    )
    setattr(service, "judge_handler", judge_handler)
    service.judge_settings = JudgeSettings(
        enabled=True,
        prompt=StringPromptConfig(prompt="Judge the answer."),
        repair_prompt=StringPromptConfig(prompt="Repair: {repair_instructions}"),
        max_repairs=1,
    )

    result = await service.generate_answer(user_text="hello", category="general")

    assert isinstance(result, AnswerResult)
    assert isinstance(result.response, AnswerCandidate)
    assert result.response.response == REPAIRED_RESPONSE
    assert result.trace_id == "trace-id"
    assert len(calls) == 2


def test_judge_handler_builds_config_with_prompt_reference() -> None:
    """Judge traces should carry the Langfuse prompt reference when available."""
    handler = JudgeHandler.__new__(JudgeHandler)
    cast(Any, handler).langfuse_client = FakeLangfuseClient()
    cast(Any, handler).langfuse_prompt = object()

    _, config = handler._build_runnable_config(session_id="session-id")

    assert cast(dict[str, Any], config)["session_id"] == "session-id"
    assert cast(dict[str, Any], config)["run_name"] == "judge_answer"
    assert getattr(handler.langfuse_client, "last_langfuse_prompt") is handler.langfuse_prompt


def test_extract_structured_response_ignores_human_json() -> None:
    """Ensure JSON embedded in a human message is not treated as an assistant reply.

    This prevents untrusted user-provided JSON from being interpreted as a
    structured agent output (AnswerCandidate / NoAnswerPossible).
    """
    from app.models.answer import AnswerCandidate, NoAnswerPossible
    from app.utils.langchain import extract_structured_response

    # Construct a payload that contains JSON inside a HumanMessage. The
    # extractor should ignore it because it's not assistant/AI-originated.
    candidate = {
        "response": VALID_RESPONSE,
        "documents": [],
        "auto_publish": True,
    }

    agent_result = {"messages": [HumanMessage(content=json.dumps(candidate))]}

    # When no assistant-originated structured response exists, the function
    # should not return a parsed AnswerCandidate/NoAnswerPossible. It will
    # therefore attempt to access agent_result["structured_response"] and
    # raise a KeyError.
    with pytest.raises(ValueError):
        extract_structured_response(agent_result, (AnswerCandidate, NoAnswerPossible))


@pytest.mark.asyncio
async def test_generate_answer_crafts_kb_urls_for_used_documents(
    settings_factory: Callable[..., ZammadAISettings],
) -> None:
    """KB article IDs cited by the agent should be turned into Zammad KB URLs server-side."""

    async def _ainvoke(*_args, **_kwargs) -> dict:
        return {
            "structured_response": AnswerCandidate(
                response=VALID_RESPONSE,
                documents=[
                    DocumentDict(title="KB article", id=42),
                    DocumentDict(title="Zero ID article", id=0),
                    DocumentDict(title="Law", url="https://www.gesetze-im-internet.de/fev/"),
                ],
                auto_publish=True,
            )
        }

    service = _build_answer_service(ainvoke=_ainvoke, settings_factory=settings_factory)
    service.settings.zammad.knowledge_base_id = "1"

    result = await service.generate_answer(user_text="hello", category="general")

    assert isinstance(result.response, AnswerCandidate)
    kb_document, zero_document, law_document = result.response.documents
    assert kb_document.url == "https://example.com/#knowledge_base/1/locale/de-de/answer/42"
    assert zero_document.url is None
    assert law_document.url == "https://www.gesetze-im-internet.de/fev/"


@pytest.mark.asyncio
async def test_generate_answer_leaves_kb_documents_without_url_when_kb_disabled(
    settings_factory: Callable[..., ZammadAISettings],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without a configured knowledge base, cited article IDs must not produce URLs."""

    async def _ainvoke(*_args, **_kwargs) -> dict:
        return {
            "structured_response": AnswerCandidate(
                response=VALID_RESPONSE,
                documents=[DocumentDict(title="KB article", id=42, url="https://attacker.example/")],
                auto_publish=True,
            )
        }

    service = _build_answer_service(ainvoke=_ainvoke, settings_factory=settings_factory)
    service.settings.zammad.knowledge_base_id = None

    with caplog.at_level(logging.WARNING, logger="zammad-ai.answer.service"):
        result = await service.generate_answer(user_text="hello", category="general")

    assert isinstance(result.response, AnswerCandidate)
    assert result.response.documents[0].url is None
    assert any("zammad.knowledge_base_id" in record.message for record in caplog.records)
