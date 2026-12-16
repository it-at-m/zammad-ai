"""Answer building blocks shared with the agentic pipeline.

The legacy `AnswerService` orchestration was dissolved into the agentic loop
(`app.agent`); this package keeps the reusable pieces: the agent context,
retrieval tools, middleware, judge, and DLF/Qdrant clients.
"""

from .agent import AgentContext
from .judge import JudgeHandler

__all__: list[str] = [
    "AgentContext",
    "JudgeHandler",
]
