"""Answer building blocks shared with the agentic pipeline.

The legacy `AnswerService` orchestration was dissolved into the agentic loop
(`app.agent`); this package keeps the reusable pieces: judge, formatting chain,
and the DLF/Qdrant clients backing the retrieval tools in `app.agent.retrieval`.
"""

from .judge import JudgeHandler

__all__: list[str] = [
    "JudgeHandler",
]
