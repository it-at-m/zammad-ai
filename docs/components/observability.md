# Observability (Langfuse)

The workflow and index job can integrate with Langfuse for tracing and prompt management.

## Features

### LLM Tracing

All calls to language models are traced using Langfuse's LangChain integration. This includes:

- Input and output text.
- Token counts and costs.
- Latency and execution steps.
- Metadata such as session IDs for grouping related traces.
- A tag with the usecase name (`usecase.name`) on every trace, so traces can be filtered by usecase in the Langfuse UI.

### Prompt Management

Prompt templates can be managed directly in the Langfuse UI. The workflow loads prompts from `app/observe/langfuse.py` by name and label, which allows prompt updates without redeploying the service.

## Integration Details

### `LangfuseClient`

This client handles:

- callback initialization for LangChain
- prompt fetching by name and label
- session tracking via request or Kafka session IDs
- trace tagging: clients created by a usecase runtime carry the usecase name as a tag, which is applied to all traces they create (via `langfuse_tags` metadata and propagated trace attributes)
- dedicated feedback traces for `StaticAnswer` and `NoAnswerPossible` responses so internal notes can always point to a Langfuse trace

### Environment Variables

Langfuse is typically configured using standard environment variables:

- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`
- `LANGFUSE_HOST`

## Implementation in Triage

The triage and answer flows wrap chain execution in traces when `langfuse_enabled` is true.

For internal feedback notes, the workflow also creates explicit Langfuse traces for static answers and no-answer results. That keeps feedback links available even when no LLM-generated trace exists.

These feedback traces reuse the session ID from the related triage run so categorization and feedback stay grouped together in Langfuse.

Retried Kafka events stay in the same session as the first failed attempt: when an event fails and is republished to the retry topic, the workflow carries its Langfuse session ID in the `session_id` Kafka header. The retry consumer reads that header and passes the session ID back into triage, so the first failure and all retry attempts are grouped under one session in the Langfuse UI. If the header is missing (for example on events published by older versions), a new session ID is generated as before.

### Agentic Pipeline Trace Shape

The agentic pipeline (agent loop graph) produces one trace per run. The graph invocation carries the Langfuse callback handler, so every node, tool call, and model generation nests under that trace in execution order.

Sub-calls that run inside the graph — the `categorize_ticket` routing sub-call, the condition extractions, the judge, and the format chain — reuse the parent run's callbacks: `LangfuseClient.build_config` omits its own callbacks whenever the call happens inside an already traced LangChain run, so these chains appear as child spans of the invoking node or tool instead of as separate traces. Outside a traced run (for example the standalone triage API) the same calls start their own trace as before, named via the `run_name` config (`categorize_ticket`, `extract_days_since_request`, `extract_processing_id`, `judge_answer`, `format_answer`).

The fixed graph nodes transport their results through the run's `AgentContext`, which a trace cannot see. Each node therefore also mirrors a human-readable outcome into the graph state (`input_guardrails`, `kb_seed`, `judge_outcome`, `formatted_answer`, `response_guardrails`), so every step in the Langfuse trace tree shows its output instead of `undefined`.

Feedback scores are written under the score name configured for the trace's usecase (`frontend.feedback.score_name`, overridable per usecase). The feedback frontend resolves the usecase from the trace's usecase tag and falls back to the root score name for untagged traces.
