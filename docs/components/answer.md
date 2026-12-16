# Answer Component

The answer package (`app/answer`) keeps the reusable answer-generation building blocks shared with the agentic loop (`app/agent`).

## Key Modules

### `app/answer/judge.py`

`JudgeHandler` evaluates a drafted answer with a structured LLM response and optional Langfuse tracing.

### `app/answer/formatting.py`

`format_answer` reformats the drafted answer (subject and response) through the configured format prompt.

### `app/answer/knowledgebase.py`

`QdrantKBClient`: retrieval from the Qdrant knowledge base, including law-scoped search and multi-query expansion.

### `app/answer/dlf.py`

`DLFClient`: retrieval from the Dienstleistungsfinder (DLF) website.

### `app/answer/multiquery_helper.py`

Multi-query expansion helpers shared by the Qdrant client and the agent loop's knowledge-base middleware.

The legacy `AnswerService` orchestration was dissolved into the agent loop; see [Agent Loop](agent.md) and `docs/agent-loop-migration.md`.
