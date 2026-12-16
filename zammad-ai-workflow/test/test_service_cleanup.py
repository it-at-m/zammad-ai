"""Tests for service cleanup ownership boundaries."""

import pytest

import app.guardrails.http_client as guardrail_module
from app.action.service import ActionService


class _FailingGuardrailService:
    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True
        raise RuntimeError("guardrail close failed")


class _DummyClient:
    def __init__(self, *_args, **_kwargs) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_action_service_cleanup_closes_owned_zammad_client_only(
    monkeypatch: pytest.MonkeyPatch,
    settings_factory,
) -> None:
    """Action cleanup should close only the Zammad client it owns; the shared guardrail service stays untouched."""
    settings = settings_factory()
    failing_guardrail = _FailingGuardrailService()
    guardrail_module._service = failing_guardrail  # ty: ignore
    monkeypatch.setattr("app.action.service.ZammadAPIClient", _DummyClient)

    service = ActionService(settings=settings, guardrail_service=failing_guardrail, langfuse_client=None)  # ty: ignore

    await service.cleanup()

    # The guardrail service is owned by the usecase runtime: the action service must
    # not close it (its close raises, which would surface here if it did).
    assert failing_guardrail.closed is False
    assert getattr(service.zammad_client, "closed") is True

    guardrail_module._service = None
