"""Tests for Langfuse trace tagging in the observe client."""

from typing import cast

from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config

from app.observe.langfuse import LangfuseClient


def test_build_config_includes_configured_tags() -> None:
    """Configured tags should be passed as langfuse_tags metadata."""
    client = LangfuseClient(tags=["legal", ""])

    config = cast(dict, client.build_config(session_id="session-id"))

    metadata = cast(dict, config["metadata"])
    assert metadata["langfuse_tags"] == ["legal"]
    assert metadata["langfuse_session_id"] == "session-id"


def test_build_config_omits_tags_when_none_configured() -> None:
    """Without tags the langfuse_tags metadata key should be absent."""
    client = LangfuseClient()

    config = cast(dict, client.build_config(session_id="session-id"))

    metadata = cast(dict, config["metadata"])
    assert "langfuse_tags" not in metadata
    assert metadata["langfuse_session_id"] == "session-id"


def test_build_config_generates_session_id_when_missing() -> None:
    """A missing session id should be generated and tags preserved."""
    client = LangfuseClient(tags=["default"])

    config = cast(dict, client.build_config())

    metadata = cast(dict, config["metadata"])
    assert metadata["langfuse_tags"] == ["default"]
    assert metadata["langfuse_session_id"]


def test_build_config_adds_run_name_when_given() -> None:
    """A run name should be set on the config so the trace span is named semantically."""
    client = LangfuseClient()

    config = cast(dict, client.build_config(session_id="session-id", run_name="categorize_ticket"))

    assert config["run_name"] == "categorize_ticket"
    assert "callbacks" in config


def test_build_config_without_run_name_omits_the_key() -> None:
    """Without a run name the config should not carry the key."""
    client = LangfuseClient()

    config = cast(dict, client.build_config(session_id="session-id"))

    assert "run_name" not in config
    assert "callbacks" in config


def test_build_config_inherits_callbacks_inside_traced_run() -> None:
    """Inside an already traced run the parent callbacks must be kept, so the call nests into the current trace."""

    class _FakeHandler:
        """Marker object standing in for the Langfuse callback handler."""

    client = LangfuseClient()
    client.langfuse_handler = _FakeHandler()  # ty: ignore[invalid-assignment]

    ambient = cast(
        RunnableConfig,
        {"callbacks": ["parent-callback-manager"], "metadata": {"langfuse_session_id": "parent-session"}},
    )
    token = var_child_runnable_config.set(ambient)
    try:
        config = cast(dict, client.build_config(session_id="nested-session", run_name="categorize_ticket"))
    finally:
        var_child_runnable_config.reset(token)

    assert "callbacks" not in config
    assert config["run_name"] == "categorize_ticket"
    metadata = cast(dict, config["metadata"])
    assert metadata["langfuse_session_id"] == "nested-session"


def test_build_config_attaches_callbacks_outside_traced_run() -> None:
    """Outside a traced run the client's own handler must start a fresh trace."""
    client = LangfuseClient()

    config = cast(dict, client.build_config(session_id="session-id"))

    assert config["callbacks"] == [client.langfuse_handler]
