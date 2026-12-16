"""Shared pytest fixtures for unit tests.

This module centralizes test setup for settings, logging, global state cleanup,
Kafka payloads, and reusable fake dependencies.
"""

import logging
import os
from collections.abc import Callable, Generator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from faststream.kafka import TestKafkaBroker
from pydantic import HttpUrl, SecretStr

from app.settings import (
    AnswerSettings,
    GenAIOpenAISettings,
    GuardrailSettings,
    KafkaSettings,
    PreparserSettings,
    TriageSettings,
    ZammadAISettings,
    ZammadAPISettings,
)
from app.settings.triage import Action, ActionRule, ActionTypes, Category, StringTriagePrompts
from app.settings.usecase import UseCaseMatch, UseCaseSettings
from test.fakes import FakeGenAIHandler, FakeLangfuseClient, FakeZammadClient

_TEST_ENV_DEFAULTS: dict[str, str] = {
    "ZAMMAD_AI_MODE": "unittest",
    "ZAMMAD_AI_DISABLE_YAML": "1",
    "ZAMMAD_AI_LANGFUSE_ENABLED": "false",
    "ZAMMAD_AI_ZAMMAD__TYPE": "api",
    "ZAMMAD_AI_ZAMMAD__BASE_URL": "https://example.com",
    "ZAMMAD_AI_ZAMMAD__AUTH_TOKEN": "test-token",
    "ZAMMAD_AI_TRIAGE": '{"categories":[{"name":"Unknown"}],"no_category_name":"Unknown","actions":[{"name":"No Action","description":"No action","type":"NoAction"}],"no_action_name":"No Action","action_rules":[],"prompts":{"type":"string","prompt_map":{"categories":"List of categories: {{categories}}","examples":"Examples: {{examples}}","role":"You are a helpful assistant that categorizes support requests into the above categories based on the content of the request."}}}',
    "ZAMMAD_AI_QDRANT__API_KEY": "test-key",
    "ZAMMAD_AI_USECASES": (
        '[{"name": "default", "description": "Default use case", '
        '"match": [{"request_type": "technischer Bürgersupport"}]}]'
    ),
}

DEFAULT_GENAI_PROMPTS = {
    "categories": "List of categories: {{categories}}",
    "examples": "Examples: {{examples}}",
    "role": "You are a helpful assistant that categorizes support requests into the above categories based on the content of the request.",
    "categorization": "Given the following support request, determine the most appropriate category from the provided list.",
    "days_since_request": "Given the following support request and the current date, determine how many days have passed since the request was made. ",
    "processing_id": "Given the following support request, determine a unique processing identifier that can be used to group related requests together.",
}


def pytest_configure() -> None:
    """Set deterministic environment defaults for all tests."""
    for key, value in _TEST_ENV_DEFAULTS.items():
        os.environ.setdefault(key, value)


@pytest.fixture(scope="session")
def base_settings() -> ZammadAISettings:
    """Provide one minimal valid settings object for reuse across tests."""
    return ZammadAISettings.model_construct(
        mode="unittest",
        langfuse_enabled=False,
        genai=GenAIOpenAISettings(),
        zammad=ZammadAPISettings(
            base_url=HttpUrl(url="https://example.com"),
            auth_token=SecretStr(secret_value="test-token"),
        ),
        kafka=KafkaSettings.model_construct(
            broker_url="localhost:9092",
            group_id="test-group",
            topic="test-topic",
            retry_topic="test-retry-topic",
            retry_delay_seconds=300,
            max_retry_attempts=3,
        ),
        triage=TriageSettings.model_construct(
            categories=[Category(name="Unknown"), Category(name="General")],
            no_category_name="Unknown",
            actions=[
                Action(name="No Action", description="No action", type=ActionTypes.NoAction),
                Action(name="Escalate", description="Escalate", type=ActionTypes.StaticAnswer),
            ],
            no_action_name="No Action",
            action_rules=[],
            prompts=StringTriagePrompts(
                type="string",
                prompt_map={
                    "categories": DEFAULT_GENAI_PROMPTS["categories"],
                    "examples": DEFAULT_GENAI_PROMPTS["examples"],
                    "role": DEFAULT_GENAI_PROMPTS["role"],
                },
            ),
        ),
        guardrails=GuardrailSettings(
            enabled=False
        ),  # Disable guardrails by default for tests; individual tests can enable with settings_factory overrides
        preparser=PreparserSettings(enabled=False),
        answer=AnswerSettings(
            ai_answer_disclaimer="",
        ),
        usecases=[
            UseCaseSettings(
                name="default",
                description="Default use case",
                match=[UseCaseMatch(request_type="technischer Bürgersupport")],
            )
        ],
    )


@pytest.fixture
def settings_factory(base_settings: ZammadAISettings) -> Callable[..., ZammadAISettings]:
    """Create a factory that produces modified copies of a ZammadAISettings instance for tests.

    The returned callable builds a deep copy of the provided base settings and applies optional overrides:
    - `action_rules`: replace the triage action rules.
    - arbitrary keyword overrides are applied via a deep update to the settings model.

    Parameters:
        base_settings (ZammadAISettings): Template settings used as the basis for produced instances.

    Returns:
        Callable[..., ZammadAISettings]: A factory callable that accepts `action_rules` and other keyword overrides and returns a new ZammadAISettings with those changes applied.
    """

    def _factory(
        *,
        action_rules: list[ActionRule] | None = None,
        **overrides: Any,
    ) -> ZammadAISettings:
        """Create a modified copy of the base ZammadAISettings with optional overrides.

        Parameters:
            action_rules (list[ActionRule] | None): If provided, replace the triage.action_rules list on the returned settings.
            **overrides (Any): Arbitrary model field updates applied via a deep model copy; keys are setting attribute names.

        Returns:
            ZammadAISettings: A new settings instance derived from the base settings with the specified modifications applied.
        """
        settings = base_settings.model_copy(deep=True)
        if action_rules is not None:
            assert settings.triage is not None
            settings.triage.action_rules = action_rules
        if overrides:
            settings = settings.model_copy(update=overrides, deep=True)
        return settings

    return _factory


@pytest.fixture(autouse=True)
def cleanup_settings_cache() -> Generator[None, None, None]:
    """Reset cached settings before and after each test."""
    from app.settings.settings import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def cleanup_log_config_cache() -> Generator[None, None, None]:
    """Reset cached logging configuration before and after each test."""
    from app.utils.logging import reset_logging_state

    reset_logging_state()
    yield
    reset_logging_state()


@pytest.fixture(autouse=True)
def cleanup_triage_singleton() -> Generator[None, None, None]:
    """Reset the shared triage singleton before and after each test to prevent state leakage.

    This fixture sets app.triage.triage._service to None before yielding and again after the test completes.
    """
    import app.triage.triage as triage_module

    triage_module._service = None
    yield
    triage_module._service = None


@pytest.fixture(autouse=True)
def mock_settings(
    monkeypatch: pytest.MonkeyPatch, settings_factory: Callable[..., ZammadAISettings]
) -> ZammadAISettings:
    """Patch the application's get_settings accessors to return a deterministic test settings instance.

    Parameters:
        settings_factory (Callable[..., ZammadAISettings]): Factory function that produces a ZammadAISettings instance for tests.

    Returns:
        ZammadAISettings: The created settings instance that will be returned by the patched get_settings calls.
    """
    settings = settings_factory()
    monkeypatch.setattr("app.settings.settings.get_settings", lambda: settings)
    monkeypatch.setattr("app.settings.get_settings", lambda: settings)
    return settings


@pytest.fixture
def mock_logger(monkeypatch: pytest.MonkeyPatch) -> logging.Logger:
    """Provide a preconfigured logger for tests and patch the application's logging factory to return it.

    Returns:
        logging.Logger: A logger named "zammad-ai.tests" with no handlers (uses a NullHandler) suitable for use in tests.
    """
    logger = logging.getLogger("zammad-ai.tests")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    monkeypatch.setattr("app.utils.logging.getLogger", lambda _name="zammad-ai": logger)
    return logger


@pytest.fixture
def temp_logconf(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Create a temporary YAML logging configuration file and return its filesystem path.

    Parameters:
        tmp_path_factory (pytest.TempPathFactory): pytest factory used to create a temporary directory for the file.

    Returns:
        str: Absolute path to the created `logconf.yaml` file.
    """
    path = tmp_path_factory.mktemp("logconf") / "logconf.yaml"
    path.write_text(
        """
version: 1
formatters:
  simple:
    format: '%(levelname)s %(name)s %(message)s'
handlers:
  console:
    class: logging.StreamHandler
    formatter: simple
    stream: ext://sys.stdout
loggers:
  zammad-ai:
    level: INFO
    handlers: [console]
    propagate: false
root:
  level: INFO
  handlers: [console]
""".strip(),
        encoding="utf-8",
    )
    return str(path)


@pytest.fixture
def kafka_message_factory() -> Callable[..., dict[str, str]]:
    """Return a factory that builds a valid Kafka payload dictionary, allowing optional string field overrides.

    The produced factory accepts keyword string arguments that override the default payload fields:
    `action`, `ticket`, `status`, `statusId`, `anliegenart`, and `lhmExtId`.

    Returns:
        Callable[..., dict[str, str]]: A callable that takes string keyword overrides and returns a payload dict with defaults applied and overrides merged in.
    """

    def _factory(**overrides: str) -> dict[str, str]:
        """Create a valid Kafka-style message payload and apply any provided field overrides.

        Parameters:
            **overrides (str): Keyword arguments where each key is a payload field name and each value
                replaces the default for that field in the returned payload.

        Returns:
            payload (dict[str, str]): A dictionary containing default message fields merged with any
            provided overrides.
        """
        payload = {
            "action": "created",
            "ticket": "3720",
            "status": "new",
            "statusId": "1",
            "anliegenart": "technischer Bürgersupport",
            "lhmExtId": "",
        }
        payload.update(overrides)
        return payload

    return _factory


@pytest.fixture
def valid_message(kafka_message_factory: Callable[..., dict[str, str]]) -> dict[str, str]:
    """Provides a backward-compatible valid Kafka message.

    Returns:
        dict: A dictionary representing a valid Kafka message payload.
    """
    return kafka_message_factory()


@pytest.fixture
def test_kafka_broker() -> Callable[[Any], TestKafkaBroker]:
    """Provide a factory that creates FastStream TestKafkaBroker instances for a router.

    Returns:
        factory (Callable[[Any], TestKafkaBroker]): A callable that accepts a router-like object and returns a TestKafkaBroker built from the router's `broker` attribute.
    """

    def _factory(router: Any) -> TestKafkaBroker:
        """Create a TestKafkaBroker bound to the provided router's broker.

        Parameters:
            router (Any): Router-like object exposing a `broker` attribute used to construct the TestKafkaBroker.

        Returns:
            TestKafkaBroker: A TestKafkaBroker instance connected to `router.broker`.
        """
        return TestKafkaBroker(router.broker)

    return _factory


@pytest.fixture
def fake_langfuse_client() -> FakeLangfuseClient:
    """Provide a FakeLangfuseClient configured for use in tests.

    Returns:
        FakeLangfuseClient: A fake Langfuse client instance suitable for test assertions and simulation.
    """
    return FakeLangfuseClient()


@pytest.fixture
def fake_genai_handler() -> FakeGenAIHandler:
    """Create a FakeGenAIHandler configured with default GenAIProviderSettings and prompts.

    Returns:
        handler (FakeGenAIHandler): A FakeGenAIHandler instance using a default GenAIOpenAISettings() and DEFAULT_GENAI_PROMPTS.
    """
    return FakeGenAIHandler(
        genai_settings=GenAIOpenAISettings(),
        prompts=DEFAULT_GENAI_PROMPTS,
    )


@pytest.fixture
def fake_zammad_client(settings_factory: Callable[..., ZammadAISettings]) -> FakeZammadClient:
    """Create a FakeZammadClient configured with Zammad API settings from test settings.

    Parameters:
        settings_factory (Callable[..., ZammadAISettings]): Factory that produces a ZammadAISettings instance; the returned settings' `zammad` attribute is used to configure the fake client.

    Returns:
        FakeZammadClient: A fake Zammad API client configured with `settings.zammad`.
    """
    settings = settings_factory()
    assert isinstance(settings.zammad, ZammadAPISettings)
    return FakeZammadClient(settings=settings.zammad)


class _ApiActionStub:
    """Action service stub that answers with a usecase-specific static answer."""

    def __init__(self, usecase_name: str) -> None:
        """Initialize the stub with the usecase name it stands in for."""
        self.usecase_name = usecase_name

    async def get_answer(self, *_args, **_kwargs) -> Any:
        """Return an AnswerResult with a static answer naming the stub's usecase."""
        from app.models.answer import AnswerResult, StaticAnswer

        return AnswerResult(response=StaticAnswer(response=f"answer from {self.usecase_name}"))

    async def cleanup(self) -> None:
        """Perform no cleanup."""
        return None


class _ApiAgentStub:
    """Agent service stub that answers with usecase-specific canned results."""

    def __init__(self, usecase_name: str) -> None:
        """Initialize the stub with the usecase name it stands in for."""
        self.usecase_name = usecase_name

    async def run_triage(self, text: str, session_id: str | None = None) -> Any:
        """Return a canned TriageResult naming the stub's usecase."""
        from app.models.triage import TriageResult
        from app.settings.triage import Action, ActionTypes, Category

        return TriageResult(
            user_text=text,
            session_id=session_id,
            category=Category(name=f"category-{self.usecase_name}"),
            action=Action(name="No Action", description="No action", type=ActionTypes.NoAction),
            reasoning=f"stub:{self.usecase_name}",
            confidence=1.0,
            extracted_values=None,
        )

    async def run_answer(
        self,
        category: str,
        action: str,
        text: str,
        session_id: str | None = None,
        ticket_id: int | None = None,
    ) -> Any:
        """Return an AnswerResult with a static answer naming the stub's usecase."""
        from app.models.answer import AnswerResult, StaticAnswer

        return AnswerResult(response=StaticAnswer(response=f"answer from {self.usecase_name}"))

    async def run_ticket_text(self, text: str, session_id: str | None = None) -> Any:
        """Return a canned pipeline result naming the stub's usecase."""
        from app.agent.service import PipelineResult
        from app.models.answer import AnswerResult, StaticAnswer

        return PipelineResult(
            triage=await self.run_triage(text, session_id),
            answer=AnswerResult(
                response=StaticAnswer(response=f"ticket answer from {self.usecase_name}"),
                trace_id=None,
            ),
        )

    async def cleanup(self) -> None:
        """Perform no cleanup."""
        return None


class _ApiUseCaseRegistry:
    """Registry stand-in exposing stub runtimes for API endpoint tests."""

    def __init__(self, runtimes: dict[str, SimpleNamespace]) -> None:
        """Initialize the registry with the given runtimes mapping."""
        self.runtimes = runtimes

    def get(self, name: str) -> SimpleNamespace:
        """Return a runtime by name, mirroring UseCaseRegistry's KeyError behavior."""
        try:
            return self.runtimes[name]
        except KeyError as e:
            raise KeyError(f"Unknown usecase: {name}") from e

    async def cleanup(self) -> None:
        """Perform no cleanup."""
        return None


def _api_runtime(name: str, settings: ZammadAISettings) -> SimpleNamespace:
    """Build a stub usecase runtime with usecase-specific triage and action stubs."""
    from app.preparser.service import PreparserService

    return SimpleNamespace(
        settings=settings,
        action_service=_ApiActionStub(name),
        agent_service=_ApiAgentStub(name),
        preparser_service=PreparserService(settings=PreparserSettings(enabled=False)),
    )


@pytest.fixture
def test_client_factory(
    monkeypatch: pytest.MonkeyPatch, settings_factory: Callable[..., ZammadAISettings]
) -> Callable[..., TestClient]:
    """Provide a factory that builds a TestClient for the backend with a stubbed usecase registry.

    The factory patches the settings accessors, replaces the usecase registry with one
    stub runtime per configured usecase, and disables the Kafka reachability check so
    the backend is built in REST-only mode without touching real services.

    Returns:
        factory (Callable[..., TestClient]): A callable that accepts an optional
        `usecases` keyword override and returns an unentered TestClient.
    """

    def _factory(*, usecases: list[UseCaseSettings] | None = None) -> TestClient:
        """Create a TestClient for the backend application with stubbed runtimes.

        Parameters:
            usecases (list[UseCaseSettings] | None): Usecase definitions to configure; defaults to the base settings' single "default" usecase.

        Returns:
            TestClient: An unentered TestClient for the freshly built backend application.
        """
        settings = settings_factory()
        if usecases is not None:
            settings = settings_factory(usecases=usecases)
        settings.kafka.silent_fallback = True

        registry = _ApiUseCaseRegistry(
            {usecase.name: _api_runtime(usecase.name, settings) for usecase in settings.usecases}
        )

        import app.api.backend as backend_module

        monkeypatch.setattr("app.settings.settings.get_settings", lambda: settings)
        monkeypatch.setattr("app.settings.get_settings", lambda: settings)
        monkeypatch.setattr(backend_module, "get_settings", lambda: settings)
        monkeypatch.setattr(backend_module, "UseCaseRegistry", lambda _settings: registry)
        monkeypatch.setattr(backend_module, "_is_kafka_reachable", lambda *_args, **_kwargs: False)
        monkeypatch.setattr(backend_module, "_backend", None)

        return TestClient(backend_module.create_backend())

    return _factory
