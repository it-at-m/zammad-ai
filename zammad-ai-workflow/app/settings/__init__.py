"""Settings models and configuration loading for Zammad AI."""

from .answer import AnswerSettings, JudgeSettings, LawToolSettings, MultiQuerySettings, QdrantSettings
from .frontend import FrontendSettings
from .genai import GenAIAnthropicSettings, GenAIOpenAISettings, GenAIProviderSettings
from .guardrails import GuardrailSettings
from .kafka import KafkaSettings
from .pipeline import PipelineSettings
from .polling import PollingSettings
from .preparser import PreparserSettings
from .settings import ZammadAISettings, get_settings
from .triage import TriageSettings
from .usecase import PollingMatch, RouterSettings, UseCaseMatch, UseCaseSettings
from .zammad import BaseZammadSettings, ZammadAPISettings, ZammadEAISettings

__all__: list[str] = [
    "AnswerSettings",
    "BaseZammadSettings",
    "FrontendSettings",
    "GenAIProviderSettings",
    "GenAIOpenAISettings",
    "GenAIAnthropicSettings",
    "get_settings",
    "KafkaSettings",
    "JudgeSettings",
    "LawToolSettings",
    "MultiQuerySettings",
    "PipelineSettings",
    "PollingSettings",
    "QdrantSettings",
    "TriageSettings",
    "UseCaseSettings",
    "UseCaseMatch",
    "PollingMatch",
    "RouterSettings",
    "ZammadAISettings",
    "ZammadAPISettings",
    "ZammadEAISettings",
    "GuardrailSettings",
    "PreparserSettings",
]
