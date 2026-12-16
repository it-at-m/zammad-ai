"""Zammad API client implementations for ticket management and knowledge base access."""

from app.settings.zammad import ZammadAPISettings, ZammadEAISettings

from .api import ZammadAPIClient
from .base import BaseZammadClient, ZammadConnectionError
from .eai import ZammadEAIClient

__all__ = [
    "BaseZammadClient",
    "ZammadAPIClient",
    "ZammadConnectionError",
    "ZammadEAIClient",
    "build_zammad_client",
]


def build_zammad_client(settings: ZammadAPISettings | ZammadEAISettings) -> BaseZammadClient:
    """Create the Zammad client matching the configured settings type.

    Parameters:
        settings (ZammadAPISettings | ZammadEAISettings): Configured Zammad settings.

    Returns:
        BaseZammadClient: The API or EAI client for the configured settings.

    Raises:
        ValueError: If the settings type is unsupported.
    """
    if isinstance(settings, ZammadAPISettings):
        return ZammadAPIClient(settings=settings)
    if isinstance(settings, ZammadEAISettings):
        return ZammadEAIClient(settings=settings)
    raise ValueError("Invalid type for Zammad settings in configuration")
