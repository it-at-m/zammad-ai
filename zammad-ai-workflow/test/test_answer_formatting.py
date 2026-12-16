"""Tests for the answer formatting chain."""

from typing import cast

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableLambda

from app.answer.formatting import format_answer
from app.models.answer import AnswerCandidate


@pytest.mark.asyncio
async def test_format_answer_links_langfuse_prompt_on_chat_prompt_template(monkeypatch: pytest.MonkeyPatch) -> None:
    """Formatting should attach the Langfuse prompt reference to the prompt template."""

    class FakeLangfuseClient:
        def __init__(self) -> None:
            self.last_langfuse_prompt: object | None = None

        def build_config(
            self,
            session_id: str | None = None,
            langfuse_prompt: object | None = None,
            run_name: str | None = None,
        ) -> dict[str, object]:
            self.last_langfuse_prompt = langfuse_prompt
            return {"session_id": session_id, "run_name": run_name}

    class FakeStructuredModel:
        def __init__(self) -> None:
            self.calls: list[tuple[object, object]] = []

        async def _ainvoke(self, prompt_input: object, config: object | None = None) -> AnswerCandidate:
            self.calls.append((prompt_input, config))
            return AnswerCandidate(
                response=(
                    "Formatierte Antwort fuer den Test mit ausreichend Laenge, damit das "
                    "AnswerCandidate-Modell validiert werden kann und der Test die eigentliche "
                    "Verkettung zwischen Prompt-Template, strukturiertem Output und Langfuse-"
                    "Metadaten prueft, ohne an einer kuenstlich zu kurzen Mock-Antwort zu scheitern."
                ),
                documents=[],
                auto_publish=True,
            )

        def as_runnable(self) -> RunnableLambda:
            return RunnableLambda(self._ainvoke)

    class FakeChatModel:
        def __init__(self, structured_model: FakeStructuredModel) -> None:
            self.schema: type[AnswerCandidate] | None = None
            self.structured_model = structured_model

        def with_structured_output(self, schema: type[AnswerCandidate]) -> RunnableLambda:
            self.schema = schema
            return self.structured_model.as_runnable()

    class FakeChatPromptTemplate:
        last_instance: "FakeChatPromptTemplate | None" = None

        def __init__(self, messages: list[tuple[str, str]]) -> None:
            self.messages = messages
            self.metadata: dict[str, object] | None = None
            FakeChatPromptTemplate.last_instance = self

        def __or__(self, other: RunnableLambda) -> RunnableLambda:
            async def _ainvoke(prompt_input: object, config: object | None = None) -> AnswerCandidate:
                return await other.ainvoke(prompt_input, config=config)  # ty: ignore

            return RunnableLambda(_ainvoke)

    monkeypatch.setattr("app.answer.formatting.ChatPromptTemplate", FakeChatPromptTemplate)

    structured_model = FakeStructuredModel()
    chat_model = FakeChatModel(structured_model)
    langfuse_client = FakeLangfuseClient()
    langfuse_prompt = object()
    response = AnswerCandidate(
        response="Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.",
        documents=[],
        auto_publish=True,
    )

    result = await format_answer(
        chat_model=cast(BaseChatModel, chat_model),
        structured_response=response,
        langfuse_client=langfuse_client,
        format_prompt="Bitte formatiere die Antwort.",
        format_langfuse_prompt=langfuse_prompt,
        session_id="session-id",
    )

    assert chat_model.schema is AnswerCandidate
    assert isinstance(FakeChatPromptTemplate.last_instance, FakeChatPromptTemplate)
    assert FakeChatPromptTemplate.last_instance.messages == [
        ("system", "Bitte formatiere die Antwort."),
        ("human", "{answer_payload}"),
    ]
    assert FakeChatPromptTemplate.last_instance.metadata == {"langfuse_prompt": langfuse_prompt}
    assert len(structured_model.calls) == 1
    assert structured_model.calls[0][0] == {"answer_payload": response.model_dump_json(indent=2)}
    config = cast(dict[str, object], structured_model.calls[0][1])
    assert cast(dict[str, object], config["configurable"])["session_id"] == "session-id"
    assert langfuse_client.last_langfuse_prompt is None
    assert result.response.startswith("Formatierte Antwort fuer den Test")
