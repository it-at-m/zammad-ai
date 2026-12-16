"""Tests for answer middleware behavior."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
from langchain.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableLambda

from app.answer.middleware import (
    KB_CONTEXT_TRUNCATED,
    KnowledgebaseQuery,
    _format_answer,
    build_context_trimming_middleware,
    build_knowledgebase_middleware,
)
from app.models.answer import AnswerCandidate
from app.settings.answer import MultiQuerySettings


class FakeQueryModel:
    """Minimal chat model fake that records structured-output usage."""

    def __init__(self, result: object | None = None) -> None:
        """Initialize the fake query model."""
        self.schema: type[KnowledgebaseQuery] | None = None
        self.calls: list[list[object]] = []
        self.result: object = {"query": "Personalausweis beantragen"} if result is None else result

    def with_structured_output(self, schema: type[KnowledgebaseQuery]) -> "FakeQueryModel":
        """Record the requested schema and return the fake model."""
        self.schema = schema
        return self

    async def ainvoke(self, messages: list[object]) -> object:
        """Record the prompt messages and return a fixed query."""
        self.calls.append(messages)
        return self.result


class FakeQdrantClient:
    """Minimal Qdrant client fake returning one document."""

    def __init__(self) -> None:
        """Initialize the fake client with no recorded calls."""
        self.calls: list[dict[str, object]] = []

    async def asearch_documents(self, **kwargs: object) -> list[tuple[Document, float]]:
        """Record the search arguments and return a fixed document."""
        self.calls.append(kwargs)
        return [
            (
                Document(
                    page_content="Der Antrag ist online moglich.",
                    metadata={
                        "answer_title": "Personalausweis",
                        "answer_body": "Der Antrag ist online moglich.",
                        "answer_id": 42,
                    },
                ),
                0.91,
            )
        ]


class FakeMultiQueryRetriever:
    """Minimal multi-query retriever fake."""

    def __init__(self, queries: list[str]) -> None:
        """Store the queries to return from the fake retriever."""
        self.queries = queries

    async def agenerate_queries(self, _query: str, _run_manager: object) -> list[str]:
        """Return the configured multi-query variants."""
        return self.queries


class FakeVectorStoreMulti:
    """Vector store fake that records multi-query calls."""

    def __init__(self) -> None:
        """Initialize the fake store with deterministic document results."""
        self.calls: list[dict[str, object]] = []
        self.doc_a = Document(page_content="A", metadata={"id": "a", "title": "Alpha"})
        self.doc_b = Document(page_content="B", metadata={"id": "b", "title": "Beta"})
        self.doc_c = Document(page_content="C", metadata={"id": "c", "title": "Gamma"})
        self.results = {
            "erste frage": [(self.doc_a, 0.4), (self.doc_b, 0.6)],
            "zweite frage": [(self.doc_a, 0.9), (self.doc_c, 0.5)],
            "Personalausweis beantragen": [(self.doc_c, 0.7)],
        }

    async def asimilarity_search_with_relevance_scores(self, **kwargs: object) -> list[tuple[Document, float]]:
        """Record the search call and return the configured results."""
        self.calls.append(kwargs)
        return self.results[str(kwargs["query"])]


@pytest.mark.asyncio
async def test_knowledgebase_middleware_injects_context_once() -> None:
    """Middleware should query KB once and reuse the cached context."""
    query_model = FakeQueryModel()
    middleware: Any = build_knowledgebase_middleware(cast(BaseChatModel, query_model))
    qdrant_client = FakeQdrantClient()
    runtime = SimpleNamespace(
        context=SimpleNamespace(qdrant_kb_client=qdrant_client, knowledgebase_context=None),
    )
    state = {"messages": [HumanMessage(content="Ich brauche einen Personalausweis.")]}

    result = await middleware.abefore_agent(state, runtime)

    assert query_model.schema is KnowledgebaseQuery
    assert len(query_model.calls) == 1
    prompt_message = cast(Any, query_model.calls[0][1])
    assert prompt_message.content.startswith("Generate a search query")
    assert qdrant_client.calls == [{"query": "Personalausweis beantragen"}]
    assert result is not None
    message = result["messages"][0]
    assert isinstance(message, SystemMessage)
    assert "Knowledge-base context" in message.content
    assert "Personalausweis" in message.content
    assert "Knowledge base article ID: 42" in message.content
    assert "https://" not in message.content
    assert runtime.context.knowledgebase_context == message.content
    assert "Der Antrag ist online moglich." in message.content

    second_result = await middleware.abefore_agent(state, runtime)

    assert second_result is None
    assert len(qdrant_client.calls) == 1


@pytest.mark.asyncio
async def test_knowledgebase_middleware_rejects_invalid_fallback_query() -> None:
    """Invalid structured output should not reach Qdrant and should yield empty context."""
    query_model = FakeQueryModel(result={"query": "x" * 201})
    middleware: Any = build_knowledgebase_middleware(cast(BaseChatModel, query_model))
    qdrant_client = FakeQdrantClient()
    runtime = SimpleNamespace(
        context=SimpleNamespace(qdrant_kb_client=qdrant_client, knowledgebase_context=None),
    )
    state: dict[str, Any] = {"messages": []}

    result = await middleware.abefore_agent(state, runtime)

    assert query_model.schema is KnowledgebaseQuery
    assert len(query_model.calls) == 1
    assert qdrant_client.calls == []
    assert result is not None
    message = result["messages"][0]
    assert isinstance(message, SystemMessage)
    assert (
        message.content == "Knowledge-base context\n\nNo relevant knowledge-base documents were found for this request."
    )
    assert runtime.context.knowledgebase_context == message.content


@pytest.mark.asyncio
async def test_knowledgebase_middleware_error_path_uses_kb_header() -> None:
    """The exception path should inject an empty KB message that the trimming middleware recognizes."""
    query_model = FakeQueryModel()
    middleware: Any = build_knowledgebase_middleware(cast(BaseChatModel, query_model))

    class FailingQdrantClient:
        """Qdrant client fake that always fails."""

        async def asearch_documents(self, **kwargs: object) -> list[tuple[Document, float]]:
            """Raise to trigger the middleware error path."""
            raise RuntimeError("qdrant unavailable")

    runtime = SimpleNamespace(
        context=SimpleNamespace(qdrant_kb_client=FailingQdrantClient(), knowledgebase_context=None),
    )
    state = {"messages": [HumanMessage(content="Ich brauche einen Personalausweis.")]}

    result = await middleware.abefore_agent(state, runtime)

    assert result is not None
    message = result["messages"][0]
    assert isinstance(message, SystemMessage)
    assert (
        message.content == "Knowledge-base context\n\nNo relevant knowledge-base documents were found for this request."
    )
    assert runtime.context.knowledgebase_context == message.content


@pytest.mark.asyncio
async def test_knowledgebase_middleware_expands_multi_query_results() -> None:
    """Middleware should fan out multi-query search terms when enabled on the KB client."""
    query_model = FakeQueryModel()
    middleware: Any = build_knowledgebase_middleware(cast(BaseChatModel, query_model))
    qdrant_client = SimpleNamespace(
        qdrant_settings=SimpleNamespace(retrieval_num_documents=2),
        multi_query_settings=MultiQuerySettings(enabled=True, include_original=True),
        multi_query_retriever=FakeMultiQueryRetriever(["erste frage", "zweite frage"]),
        vectorstore=FakeVectorStoreMulti(),
    )
    runtime = SimpleNamespace(context=SimpleNamespace(qdrant_kb_client=qdrant_client, knowledgebase_context=None))
    state = {"messages": [HumanMessage(content="Ich brauche einen Personalausweis.")]}

    result = await middleware.abefore_agent(state, runtime)

    assert query_model.schema is KnowledgebaseQuery
    assert len(query_model.calls) == 1
    assert [call["query"] for call in qdrant_client.vectorstore.calls] == [
        "erste frage",
        "zweite frage",
        "Personalausweis beantragen",
    ]
    assert result is not None
    message = result["messages"][0]
    assert isinstance(message, SystemMessage)
    assert "Knowledge-base context" in message.content
    assert "Search query: Personalausweis beantragen" in message.content
    assert "1. Alpha (score: 0.900)" in message.content
    assert "2. Gamma (score: 0.700)" in message.content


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

    monkeypatch.setattr("app.answer.middleware.ChatPromptTemplate", FakeChatPromptTemplate)

    structured_model = FakeStructuredModel()
    chat_model = FakeChatModel(structured_model)
    langfuse_client = FakeLangfuseClient()
    langfuse_prompt = object()
    response = AnswerCandidate(
        response="Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.",
        documents=[],
        auto_publish=True,
    )

    result = await _format_answer(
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


def _tool_call(call_id: str, query: str, name: str = "search_knowledgebase") -> dict[str, object]:
    """Build a minimal tool call payload for AI messages."""
    return {"name": name, "args": {"query": query}, "id": call_id, "type": "tool_call"}


@pytest.mark.asyncio
async def test_context_trimming_middleware_noop_within_budget() -> None:
    """Messages within the budget should be left unchanged."""
    middleware: Any = build_context_trimming_middleware(context_window_tokens=100000, reserved_output_tokens=100)
    state = {
        "messages": [
            SystemMessage(content="Knowledge-base context"),
            HumanMessage(content="Ich brauche einen Personalausweis."),
            AIMessage(content="Hier ist die Antwort."),
        ]
    }

    assert await middleware.abefore_model(state, None) is None


@pytest.mark.asyncio
async def test_context_trimming_middleware_noop_keeps_identified_kb_message() -> None:
    """A KB message with an explicit id should not be replaced when no truncation is needed."""
    middleware: Any = build_context_trimming_middleware(context_window_tokens=100000, reserved_output_tokens=100)
    state = {
        "messages": [
            SystemMessage(content="Knowledge-base context", id="kb-context-1"),
            HumanMessage(content="Ich brauche einen Personalausweis.", id="human-1"),
            AIMessage(content="Hier ist die Antwort.", id="ai-1"),
        ]
    }

    assert await middleware.abefore_model(state, None) is None


def test_context_trimming_middleware_rejects_non_positive_budget() -> None:
    """A non-positive context budget should fail fast instead of skipping trimming."""
    with pytest.raises(ValueError, match="Context budget must be positive"):
        build_context_trimming_middleware(context_window_tokens=100, reserved_output_tokens=200, overhead_tokens=8192)


@pytest.mark.asyncio
async def test_context_trimming_middleware_drops_oldest_tool_exchanges() -> None:
    """The oldest tool exchanges should be dropped first while system and human messages are preserved."""
    middleware: Any = build_context_trimming_middleware(
        context_window_tokens=1500,
        reserved_output_tokens=0,
        overhead_tokens=0,
    )
    long_result = "x" * 3000
    state = {
        "messages": [
            SystemMessage(content="Knowledge-base context"),
            HumanMessage(content="Ich brauche einen Personalausweis."),
            AIMessage(content="", tool_calls=[_tool_call("call_1", "erste frage")]),
            ToolMessage(content=long_result, tool_call_id="call_1"),
            AIMessage(content="", tool_calls=[_tool_call("call_2", "zweite frage")]),
            ToolMessage(content=long_result, tool_call_id="call_2"),
            HumanMessage(content="Folgefrage"),
        ]
    }

    result = await middleware.abefore_model(state, None)

    assert result is not None
    updates = result["messages"]
    assert isinstance(updates[0], RemoveMessage)
    kept = updates[1:]
    assert isinstance(kept[0], SystemMessage)
    assert kept[1].content == "Ich brauche einen Personalausweis."
    assert isinstance(kept[2], AIMessage)
    assert kept[2].tool_calls[0]["id"] == "call_2"
    assert isinstance(kept[3], ToolMessage)
    assert kept[3].tool_call_id == "call_2"
    assert kept[4].content == "Folgefrage"
    assert len(kept) == 5


@pytest.mark.asyncio
async def test_context_trimming_middleware_applies_best_effort_trim_when_budget_cannot_be_met() -> None:
    """When protected messages alone exceed the budget, removable exchanges are still dropped."""
    middleware: Any = build_context_trimming_middleware(
        context_window_tokens=1000,
        reserved_output_tokens=0,
        overhead_tokens=0,
    )
    state = {
        "messages": [
            SystemMessage(content="y" * 6000),
            HumanMessage(content="Ich brauche einen Personalausweis."),
            AIMessage(content="", tool_calls=[_tool_call("call_1", "erste frage")]),
            ToolMessage(content="x" * 3000, tool_call_id="call_1"),
        ]
    }

    result = await middleware.abefore_model(state, None)

    assert result is not None
    kept = result["messages"][1:]
    assert len(kept) == 2
    assert isinstance(kept[0], SystemMessage)
    assert kept[1].content == "Ich brauche einen Personalausweis."


@pytest.mark.asyncio
async def test_context_trimming_middleware_truncates_kb_to_keep_latest_tool_exchange() -> None:
    """The KB context is reduced before the latest completed tool exchange is dropped."""
    middleware: Any = build_context_trimming_middleware(
        context_window_tokens=1200,
        reserved_output_tokens=0,
        overhead_tokens=0,
    )
    kb_context = "Knowledge-base context\n\n" + "x" * 3000
    state = {
        "messages": [
            SystemMessage(content=kb_context),
            HumanMessage(content="Ich brauche einen Personalausweis."),
            AIMessage(content="", tool_calls=[_tool_call("call_1", "erste frage")]),
            ToolMessage(content="y" * 3000, tool_call_id="call_1"),
            AIMessage(content="", tool_calls=[_tool_call("call_2", "zweite frage")]),
            ToolMessage(content="y" * 3000, tool_call_id="call_2"),
            HumanMessage(content="Folgefrage"),
        ]
    }

    result = await middleware.abefore_model(state, None)

    assert result is not None
    kept = result["messages"][1:]
    assert len(kept) == 4
    assert isinstance(kept[0], SystemMessage)
    assert kept[0].content.startswith("Knowledge-base context")
    assert KB_CONTEXT_TRUNCATED in kept[0].content
    assert len(kept[0].content) < len(kb_context)
    assert isinstance(kept[1], AIMessage)
    assert kept[1].tool_calls[0]["id"] == "call_2"
    assert isinstance(kept[2], ToolMessage)
    assert kept[2].tool_call_id == "call_2"
    assert kept[3].content == "Folgefrage"
    assert count_tokens_approximately(kept, chars_per_token=3.0) <= 1200


@pytest.mark.asyncio
async def test_context_trimming_middleware_keeps_latest_tool_exchange_when_kb_exceeds_budget() -> None:
    """Two successive retrieval calls keep the latest tool exchange when the KB context exceeds the budget."""
    middleware: Any = build_context_trimming_middleware(
        context_window_tokens=1200,
        reserved_output_tokens=0,
        overhead_tokens=0,
    )
    kb_context = "Knowledge-base context\n\n" + "x" * 10000
    state = {
        "messages": [
            SystemMessage(content=kb_context),
            HumanMessage(content="Ich brauche einen Personalausweis."),
            AIMessage(content="", tool_calls=[_tool_call("call_1", "erste frage")]),
            ToolMessage(content="y" * 3000, tool_call_id="call_1"),
            AIMessage(content="", tool_calls=[_tool_call("call_2", "zweite frage")]),
            ToolMessage(content="y" * 3000, tool_call_id="call_2"),
            HumanMessage(content="Folgefrage"),
        ]
    }

    result = await middleware.abefore_model(state, None)

    assert result is not None
    kept = result["messages"][1:]
    assert len(kept) == 4
    assert isinstance(kept[0], SystemMessage)
    assert kept[0].content.startswith("Knowledge-base context")
    assert KB_CONTEXT_TRUNCATED in kept[0].content
    assert isinstance(kept[1], AIMessage)
    assert kept[1].tool_calls[0]["id"] == "call_2"
    assert isinstance(kept[2], ToolMessage)
    assert kept[2].tool_call_id == "call_2"
    assert kept[3].content == "Folgefrage"
    assert count_tokens_approximately(kept, chars_per_token=3.0) <= 1200


@pytest.mark.asyncio
async def test_context_trimming_middleware_truncates_kb_when_budget_cannot_be_met() -> None:
    """The KB context should be truncated against the best-effort trimmed messages."""
    middleware: Any = build_context_trimming_middleware(
        context_window_tokens=1200,
        reserved_output_tokens=0,
        overhead_tokens=0,
    )
    state = {
        "messages": [
            SystemMessage(content="y" * 6000),
            SystemMessage(content="Knowledge-base context\n\n" + "x" * 3000),
            HumanMessage(content="Ich brauche einen Personalausweis."),
            AIMessage(content="", tool_calls=[_tool_call("call_1", "erste frage")]),
            ToolMessage(content="z" * 3000, tool_call_id="call_1"),
        ]
    }

    result = await middleware.abefore_model(state, None)

    assert result is not None
    kept = result["messages"][1:]
    assert len(kept) == 3
    assert isinstance(kept[0], SystemMessage)
    assert isinstance(kept[1], SystemMessage)
    assert kept[1].content == "Knowledge-base context\n\n" + KB_CONTEXT_TRUNCATED
    assert kept[2].content == "Ich brauche einen Personalausweis."


@pytest.mark.asyncio
async def test_context_trimming_middleware_restores_kb_context_after_dropping_latest_tool_exchange() -> None:
    """Giving up the latest tool exchange frees space, so the KB context is re-grown instead of staying minimal."""
    middleware: Any = build_context_trimming_middleware(
        context_window_tokens=1200,
        reserved_output_tokens=0,
        overhead_tokens=0,
    )
    kb_context = "Knowledge-base context\n\n" + "x" * 6000
    state = {
        "messages": [
            SystemMessage(content=kb_context),
            HumanMessage(content="Ich brauche einen Personalausweis."),
            AIMessage(content="", tool_calls=[_tool_call("call_1", "erste frage")]),
            ToolMessage(content="y" * 3000, tool_call_id="call_1"),
            AIMessage(content="", tool_calls=[_tool_call("call_2", "zweite frage")]),
            ToolMessage(content="z" * 6000, tool_call_id="call_2"),
            HumanMessage(content="Folgefrage"),
        ]
    }

    result = await middleware.abefore_model(state, None)

    assert result is not None
    kept = result["messages"][1:]
    assert len(kept) == 2
    assert isinstance(kept[0], SystemMessage)
    assert kept[0].content.startswith("Knowledge-base context")
    assert KB_CONTEXT_TRUNCATED in kept[0].content
    assert len(kept[0].content) > len("Knowledge-base context\n\n") + len(KB_CONTEXT_TRUNCATED)
    assert "x" * 100 in kept[0].content
    assert kept[1].content == "Folgefrage"
    assert count_tokens_approximately(kept, chars_per_token=3.0) <= 1200


@pytest.mark.asyncio
async def test_context_trimming_middleware_releases_law_when_exchange_trimmed() -> None:
    """Trimmed law tool exchanges should allow re-retrieval of the law in the same run."""
    middleware: Any = build_context_trimming_middleware(
        context_window_tokens=1200,
        reserved_output_tokens=0,
        overhead_tokens=0,
        law_ids_by_tool_name={"search_law_munich": "munich-law"},
    )
    runtime = SimpleNamespace(context=SimpleNamespace(searched_laws={"munich-law", "other-law"}))
    state = {
        "messages": [
            HumanMessage(content="Ich brauche einen Personalausweis."),
            AIMessage(content="", tool_calls=[_tool_call("call_1", "erste frage", name="search_law_munich")]),
            ToolMessage(content="x" * 3000, tool_call_id="call_1"),
            AIMessage(content="", tool_calls=[_tool_call("call_2", "zweite frage")]),
            ToolMessage(content="y" * 3000, tool_call_id="call_2"),
            HumanMessage(content="Folgefrage"),
        ]
    }

    result = await middleware.abefore_model(state, runtime)

    assert result is not None
    kept = result["messages"][1:]
    assert len(kept) == 4
    assert "munich-law" not in runtime.context.searched_laws
    assert "other-law" in runtime.context.searched_laws


@pytest.mark.asyncio
async def test_context_trimming_middleware_keeps_law_state_when_law_exchange_retained() -> None:
    """Retained law tool exchanges should keep the law marked as searched."""
    middleware: Any = build_context_trimming_middleware(
        context_window_tokens=1200,
        reserved_output_tokens=0,
        overhead_tokens=0,
        law_ids_by_tool_name={"search_law_munich": "munich-law"},
    )
    runtime = SimpleNamespace(context=SimpleNamespace(searched_laws={"munich-law"}))
    state = {
        "messages": [
            HumanMessage(content="Ich brauche einen Personalausweis."),
            AIMessage(content="", tool_calls=[_tool_call("call_1", "erste frage")]),
            ToolMessage(content="x" * 3000, tool_call_id="call_1"),
            AIMessage(content="", tool_calls=[_tool_call("call_2", "zweite frage", name="search_law_munich")]),
            ToolMessage(content="y" * 3000, tool_call_id="call_2"),
            HumanMessage(content="Folgefrage"),
        ]
    }

    result = await middleware.abefore_model(state, runtime)

    assert result is not None
    assert runtime.context.searched_laws == {"munich-law"}


@pytest.mark.asyncio
async def test_context_trimming_middleware_truncates_oversized_kb_context() -> None:
    """An oversized KB system message should be truncated instead of bypassing the guard."""
    middleware: Any = build_context_trimming_middleware(
        context_window_tokens=1000,
        reserved_output_tokens=0,
        overhead_tokens=0,
    )
    state = {
        "messages": [
            SystemMessage(content="Knowledge-base context\n\n" + "x" * 10000),
            HumanMessage(content="Ich brauche einen Personalausweis."),
        ]
    }

    result = await middleware.abefore_model(state, None)

    assert result is not None
    kept = result["messages"][1:]
    assert len(kept) == 2
    assert isinstance(kept[0], SystemMessage)
    assert len(kept[0].content) < 10000
    assert "truncated" in kept[0].content
