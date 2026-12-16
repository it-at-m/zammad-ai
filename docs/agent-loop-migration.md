# Plan: Merge the Zammad-AI workflow into one agentic loop

**Status:** Agreed (plan v3, final)
**Date:** 2026-12-14
**Sketch:** `docs/sketch/agent-graph.excalidraw`
**Rollback strategy:** complete change, no runtime mode switch — rollback = git revert.

---

## 1. Goal

Replace the current three-service pipeline (`TriageService` → `ActionService.get_answer` → `AnswerService`) with **one agentic loop**: a single `create_agent` run per ticket that decides **when and what** to call — retrieval, routing, re-routing — and submits a structured result. Fixed, deterministic nodes stay around the loop for everything that must not depend on model behavior: guardrails (in/out), judge, formatting.

The loop gives us what the fixed pipeline cannot: the agent can **go back anytime** (re-categorize after reading a law, switch retrieval source, re-resolve the action) and the ordering is no longer hardcoded.

## 2. Target architecture

```
START → guardrails_input ──(blocked)──→ END (blocked result)
        (fixed node) │
                     ▼
        [KB context seeded once at entry]
                     ▼
        ┌── agent loop (create_agent) ◄────────────────────┐
        │   tools:                                        │
        │     route_request()      ← categorize chain +   │
        │                             action rules inside │
        │     search_knowledgebase(query)                 │
        │     search_website(query)      (DLF)            │
        │     search_law_<id>(query)                      │
        │     submit_answer / submit_no_answer            │
        │     (triage mode: route_request + submit_triage │
        │      only, retrieval/answer tools hidden)       │
        └─────────────────────────────────────────────────┘
             │  agent decides WHEN to route (before/after
             │  retrieval, re-route anytime)
             │  middleware rejects submit until category + action exist
             │  NoAction / StaticAnswer → deterministic loop exit
             ▼
        judge ──(fail + repairs left → repair message → back into loop)
             │ (pass / exhausted → auto_publish=False)
             ▼
        guardrails_response → format → END (AnswerResult | TriageResult)
```

### What is model-decided vs. deterministic

| Model-decided (the loop) | Deterministic (fixed nodes / tools) |
|---|---|
| When to route, when to retrieve, when to stop | Guardrails input + response |
| Which sources to search, how often | `route_request` internals (categorize chain, action rules, extractions) |
| Whether to re-categorize / re-route | Judge + repair loop bounds |
| Answer strategy within the tools | Formatting, sanitization, disclaimer, KB URL crafting |

## 3. Locked design decisions

1. **Loop freedom — free loop, gated submit.** The agent decides order and repetition of routing/retrieval freely, but middleware rejects `submit_*` until `route_request` succeeded (category + action exist in context). Tool error feedback lets the model self-correct.
2. **Single `route_request()` tool.** One tool call = categorize + action resolution. Internally:
   - the existing categorize chain (`GenAIHandler.categorize_ticket`) as a **sub-call** — the big triage prompt is the classifier, not boilerplate;
   - action-rule evaluation (extracted from `TriageService.get_action_name`) incl. `days_since_request` / `processing_id` extraction sub-calls (kept inside the tool, triggered only when a rule needs them);
   - returns category + action + reasoning; writes them to the shared `AgentContext`.
3. **Why the categorize sub-call stays** (decided after reading the real prompts):
   - `categories.prompt.md` (355 lines) + `examples.prompt.md` (~30 real-ticket few-shot examples) are hard-won domain knowledge — the classifier itself.
   - Line 261 of the categories prompt is architecturally decisive: triage and answer stages **intentionally apply different standards** ("spätere Ablehnung in der Answer-Stufe ist kein eigener Grund…"). One shared context would cross-contaminate (e.g. MPU rules biasing answer refusal).
   - Keeps `triage_model` / `triage_temperature` / Langfuse prompt versioning for that call.
   - Cost note: folding ~10k tokens of triage rules into the loop context would be paid on *every* turn; the dedicated sub-call is cheaper overall.
4. **Triage knowledge restructure — Langfuse blocks.** The monolithic prompt is split by concern (see §4). All ~30 few-shot examples are **kept**.
5. **KB seed once at entry** (`build_kb_context` from `app/agent/context_middleware.py`, sets `AgentContext.knowledgebase_context` — the existing middleware then skips its own query generation). Agent tools cover everything beyond the seed.
6. **`/api/v1/triage`** = same loop in triage mode: only `route_request` + `submit_triage` available; retrieval/answer tools hidden; submit schema = triage result.
7. **Graph ends at the result.** No Zammad I/O in the loop. `ActionService` is slimmed to: dedup checks, posting answers/drafts/notes, feedback links, pending-close scheduling, Kafka outcome metrics. It consumes the finished result.
8. **One guardrail evaluation at entry** instead of today's duplicated triage+answer input checks; response guardrails become a fixed node. `GuardrailBlockedError` still propagates to `ActionService` (blocked-answer note handling unchanged).
9. **Broker semantics preserved.** After in-tool categorize retries are exhausted, `TriageCategoryWrongError` is raised with the last confidence → `classify_exception` (NACK_RETRY vs ACK_DROP via `category_wrong_retry_confidence_threshold`) keeps working unchanged.
10. **`langgraph==1.2.25`** pinned as explicit dependency (already locked transitively).

## 4. Triage knowledge restructure

The 536-line blob (`triage.prompt.md` 79 + `role.prompt.md` 6 + `categories.prompt.md` 355 + `examples.prompt.md` 181) is split into **Langfuse-managed blocks**, assembled at startup into the route tool's classification prompt (triage model, temp 0, structured output — mechanics unchanged):

| Layer | Content | Home | Size |
|---|---|---|---|
| Routing policy | Sender identification, intent-over-keywords, main-concern rule, specificity rule, confidence calibration, priority checklist | Langfuse (shared across usecases), distilled from `triage.prompt.md` + `role.prompt.md` | ~50 lines |
| Category knowledge | Per category: crisp definition + decisive boundary rules + exclusions (Verlängerung-Sonderregel, excluded topics MPU/AFS/Nachreichung/Blitzer, staff-reply detection) | Langfuse blocks, one per category, injected at startup | ~25–40 lines each |
| Examples | All ~30 few-shot examples unchanged | Langfuse block (file fallback for local dev) | as-is |

- **What gets cut:** "typische Formulierungen" phrase lists (they contradict the intent-over-keywords meta-rule), duplicated staff-reply rules, repeated example phrases. **What stays:** all boundary rules, exclusion lists, the priority checklist, all examples.
- Prompt sources reuse the existing `string/file/langfuse` machinery: file layout `prompts/triage/policy.prompt.md`, `prompts/triage/categories/<name>.prompt.md`, `examples.prompt.md` for local dev; Langfuse for ops iteration. Naming convention per usecase namespace — exact names fixed in M0.
- **Startup validation:** every `triage.categories` entry must have a matching category block (warn on orphan blocks). Config names and Langfuse blocks are coupled — enforced, not hoped for.
- Retired: `prompts/triage/triage.prompt.md`, `role.prompt.md` (distilled into the policy block). Kept: `days_since_request.prompt.md`, `processing_id.prompt.md` (extraction sub-calls stay).

## 5. Regression harness (built before anything moves)

- Record **golden categorization outputs** from the *current* chain on a curated ticket sample → committed fixture (e.g. `test/golden/routing_golden.json`).
- The new `route_request` tool is compared against the golden file in CI. This validates both the loop restructure and the prompt restructure, and stays as the **permanent eval set** for future prompt iteration.
- Sample: the examples-prompt tickets + additional tickets, **anonymized** (existing examples contain real-looking names — handle accordingly when extending).

## 6. File-level changes

**New — `app/agent/`:**
- `context.py` — extended `AgentContext` (category, action, attempt counters, seeded KB context)
- `tools.py` — `route_request`, `submit_answer` / `submit_no_answer` / `submit_triage`
- `middleware.py` — submit gate, deterministic loop-exit on non-AIAnswer actions; reuses context-trimming middleware
- `graph.py` — `build_agent_graph()`: guardrails entry, KB seed, loop, judge/repair edges, response guardrails, format
- `service.py` — facade: `run_ticket(ticket) -> PipelineResult`, `run_triage(text, session_id) -> TriageResult`, `run_answer(category, action, text, session_id, ticket_id) -> AnswerResult`; prompt assembly, metrics, `get_prompt_versions()`, `cleanup()`

**Reused as-is:** `app/answer/{agent,knowledgebase,dlf,judge,middleware}.py` (KB context builder exported), `app/triage/{genai_handler,helper}.py`, guardrails client, preparser, Zammad clients.

**Dissolved:** `TriageService` orchestration (`perform_triage` / `predict_category` / `get_action_name`), `AnswerService.generate_answer` / `_judge_and_repair`, `ActionService.get_answer` GenAI parts, `prompts/triage/triage.prompt.md` + `role.prompt.md`.

**Slimmed:** `ActionService` → Zammad I/O only (dedup, post answer/draft/notes, feedback links, pending-close, outcome metrics).

**Rewired:** `app/usecases/registry.py`, `app/api/v1/{triage,answer}.py` (same request/response contracts), `app/kafka/{helper,broker}.py`, `app/polling/service.py`.

**Config/deps:** `pyproject.toml` `langgraph==1.2.25`; new `pipeline` settings (`max_agent_turns`, `max_categorize_attempts`); `config.example.yaml` prompt_map updated for the new block structure; `triage_model`/`triage_temperature`/`triage_reasoning_effort` **kept**.

## 7. Two-dev split

### M0 — together, half a day (makes parallel work safe)

1. Pin `langgraph==1.2.25` (one commit).
2. Commit **stub files freezing the three coupling points** (signatures + docstrings only):
   - **Facade protocol** (`app/agent/service.py`): the three `run_*` signatures + `PipelineResult` + exception contract (which errors propagate unchanged to Kafka classification).
   - **`AgentContext` contract**: exactly which fields `route_request` writes and the submit gate reads.
   - **`RoutingPromptAssembler` interface**: returns the composed classification prompt. *This is the key seam — A builds against the old prompt, B swaps in the new blocks later without touching the tool.*
   - Golden fixture format for the harness.

### Dev A — loop machinery (owns `app/agent/`, fake-model tests)

| Milestone | Work |
|---|---|
| M1 | `context.py`, submit tools, gating middleware + non-AIAnswer loop-exit (Context7 check on langchain 1.5.2 middleware hooks lives here), unit tests with scripted fake models |
| M2 | `route_request` tool: categorize sub-call **via the old composed prompt through the assembler interface** + extracted rule helper |
| M3 | Graph assembly (guardrails nodes, KB seed, judge/repair edges, format) + facade + integration tests |
| M4 | Metrics wiring, `get_prompt_versions()`, `cleanup()`, fix integration fallout from B's rewire |
| M5 | ADR + `docs/components/agent.md` |

### Dev B — knowledge & perimeter (owns `prompts/`, fixtures, old-code surgery)

| Milestone | Work |
|---|---|
| M1 | Extract action-rule evaluation from `TriageService`, export KB context builder, unify prompt resolution — behavior-neutral, suite green. **Unblocks A's M2.** |
| M2 | Prompt restructure into Langfuse blocks (policy, per-category, all examples) + file fallbacks + startup validation; golden-set harness recorded from the current chain, green |
| M3 | Swap the assembler implementation to the new blocks — **one small PR touching only the assembler**; harness old-vs-new comparison green |
| M4 | Rewire `registry` / `api/v1` / `kafka` / `polling` to the facade; slim `ActionService`; adjust those tests |
| M5 | Joint deletion of dissolved orchestration; component docs + Langfuse migration notes |

### Sequencing & conflict rules

- **Merge-order guards:** B's M1 before A's M2; B's M3 after A's M2. Everything else parallel.
- **Zero file overlap until M4:** A lives in `app/agent/` + fake-model tests; B lives in `app/triage`, `app/answer/middleware.py`, `prompts/`, test fixtures. Only cross-touchpoint: the assembler swap (single file).
- **Balance valve:** if uneven, move the Kafka/polling rewire to A at M4; B takes all docs.

## 8. Commit plan (Conventional Commits)

1. `chore(deps)`: pin `langgraph==1.2.25`
2. `refactor`: extract shared helpers (action-rule eval, KB context builder export, prompt resolution) — behavior-neutral, suite green
3. `test(eval)`: golden-set harness (record current chain outputs)
4. `feat(agent)`: route tool + prompt assembly + gating middleware + unit tests (harness comparison green)
5. `feat(agent)`: loop assembly + facade + integration tests
6. `feat`: rewire registry / API / Kafka / polling
7. `refactor(action)`: slim `ActionService`
8. `refactor`: delete dissolved orchestration + retired prompts/tests
9. `docs`: ADR + component docs + Langfuse migration notes

**Quality gates per commit:** `uv run pytest`, `uv run ruff check --fix .`, `uv run ruff format .`, `uv run ty check`.

## 9. Risks & behavior preservation

| Risk | Mitigation |
|---|---|
| Loop cost variance (more turns) | `pipeline.max_agent_turns` budget → exhaustion maps to `NoAnswerPossible` path; tool descriptions discourage redundant searches (pattern proven in the law tools) |
| Classification quality after prompt restructure | Golden-set harness (§5) gates the swap; all boundary rules and examples preserved |
| Langfuse trace shape changes (one trace, tools as child spans) | Session IDs stable; flag dashboard/alert impact in migration notes |
| Metrics continuity | Keep `zammad_ai_triage_run_duration_seconds` + `zammad_ai_answer_run_duration_seconds` (emitted from triage-mode / answer-mode runs) + add `zammad_ai_agent_tool_calls_total{tool}` |
| Kafka ACK/NACK semantics | `TriageCategoryWrongError` raised with last confidence after in-tool retries → `classify_exception` unchanged |
| `/api/v1/prompt_versions` | Facade exposes `get_prompt_versions()` |
| langchain 1.5.2 middleware specifics (gating hook, loop-exit jump) | Verify via Context7 during Dev A M1; fallback: instructive tool result |
| Attachment parsing / truncation edge cases | Moved verbatim into the entry path; existing tests cover `max_user_text_length` behavior |

## 10. Onboarding pointers (key files)

- `app/answer/agent.py` — the existing `create_agent` + retrieval tools (the loop's core already exists here)
- `app/answer/service.py` — judge/repair + formatting to be re-expressed as graph nodes
- `app/triage/triage.py` — categorization + action rules to be extracted (`get_action_name` → shared helper)
- `app/triage/genai_handler.py` — the structured-output sub-call chains (route tool reuses them)
- `app/action/service.py` — the Zammad I/O that stays
- `app/usecases/registry.py` — where the facade gets wired
- `app/kafka/helper.py` (`classify_exception`) — the error-classification contract to preserve
- `prompts/triage/*.md` — the knowledge being restructured
- `docs/sketch/agent-graph.excalidraw` — the original sketch
