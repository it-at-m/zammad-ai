"""Tests for the agentic loop submit tools."""

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from app.agent.context import AgentContext
from app.agent.tools import (
    SUBMIT_TOOL_NAMES,
    build_submit_tools,
    submit_answer,
    submit_no_answer,
    submit_triage,
)
from app.models.answer import AnswerCandidate, DocumentDict, NoAnswerPossible
from app.settings.triage import Action, ActionTypes, Category

VALID_RESPONSE = "x" * 200
VALID_SUBJECT = "x" * 50


def make_context(**overrides: Any) -> AgentContext:
    """Build an AgentContext without validation for direct tool invocation."""
    values: dict[str, Any] = {
        "qdrant_kb_client": SimpleNamespace(),
        "dlf_client": None,
    }
    values.update(overrides)
    return AgentContext.model_construct(**values)


def make_runtime(context: AgentContext) -> Any:
    """Build a minimal tool runtime carrying the given context."""
    return SimpleNamespace(context=context)


def routed_context() -> AgentContext:
    """Build a context that already passed routing, as `route_request` would leave it."""
    return make_context(
        category=Category(name="Ausweis"),
        action=Action(name="AI Answer", description="d", type=ActionTypes.AIAnswer),
    )


@pytest.mark.asyncio
async def test_submit_answer_stores_candidate_in_context() -> None:
    """The submit_answer tool stores the validated candidate and confirms to the agent."""
    context = routed_context()
    documents = [DocumentDict(title="Personalausweis", id=42)]

    result = await submit_answer.coroutine(  # ty: ignore
        runtime=make_runtime(context),
        response=VALID_RESPONSE,
        documents=documents,
        subject=VALID_SUBJECT,
        auto_publish=False,
    )

    assert result == "Answer submitted."
    stored = context.submitted_answer
    assert isinstance(stored, AnswerCandidate)
    assert stored.response == VALID_RESPONSE
    assert stored.subject == VALID_SUBJECT
    assert stored.documents == documents
    assert stored.auto_publish is False


@pytest.mark.asyncio
async def test_submit_answer_defaults_subject_and_auto_publish() -> None:
    """Omitted optional fields fall back to the schema defaults."""
    context = routed_context()

    await submit_answer.coroutine(  # ty: ignore
        runtime=make_runtime(context),
        response=VALID_RESPONSE,
        documents=[],
    )

    stored = context.submitted_answer
    assert isinstance(stored, AnswerCandidate)
    assert stored.subject is None
    assert stored.auto_publish is True


@pytest.mark.asyncio
async def test_submit_answer_rejects_invalid_payload() -> None:
    """A payload violating the schema constraints is rejected before it is stored."""
    context = routed_context()

    with pytest.raises(ValidationError):
        await submit_answer.coroutine(  # ty: ignore
            runtime=make_runtime(context),
            response="too short",
            documents=[],
        )

    assert context.submitted_answer is None


@pytest.mark.asyncio
async def test_submit_no_answer_stores_payload_in_context() -> None:
    """The submit_no_answer tool stores the validated reasoning and confirms to the agent."""
    context = routed_context()
    reasoning = "x" * 100

    result = await submit_no_answer.coroutine(  # ty: ignore
        runtime=make_runtime(context),
        reasoning=reasoning,
    )

    assert result == "No-answer submitted."
    stored = context.submitted_answer
    assert isinstance(stored, NoAnswerPossible)
    assert stored.reasoning == reasoning


@pytest.mark.asyncio
async def test_submit_no_answer_rejects_short_reasoning() -> None:
    """A too-short no-answer reasoning is rejected before it is stored."""
    context = routed_context()

    with pytest.raises(ValidationError):
        await submit_no_answer.coroutine(  # ty: ignore
            runtime=make_runtime(context),
            reasoning="too short",
        )

    assert context.submitted_answer is None


@pytest.mark.asyncio
async def test_submit_triage_sets_flag_and_note() -> None:
    """The submit_triage tool signals a final routing decision and stores the note."""
    context = routed_context()

    result = await submit_triage.coroutine(  # ty: ignore
        runtime=make_runtime(context),
        note="Routing confirmed.",
    )

    assert result == "Triage submitted."
    assert context.submitted_triage is True
    assert context.submitted_triage_note == "Routing confirmed."


@pytest.mark.asyncio
async def test_submit_triage_without_note() -> None:
    """The triage note stays None when the agent submits without one."""
    context = routed_context()

    result = await submit_triage.coroutine(  # ty: ignore
        runtime=make_runtime(context),
    )

    assert result == "Triage submitted."
    assert context.submitted_triage is True
    assert context.submitted_triage_note is None


def test_build_submit_tools_configures_expected_failures() -> None:
    """All submit tools surface expected failures back to the agent."""
    tools = build_submit_tools()

    assert [tool.name for tool in tools] == sorted(SUBMIT_TOOL_NAMES)
    assert all(tool.handle_tool_error for tool in tools)
