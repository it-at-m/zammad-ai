"""Settings model for indexing into multiple Qdrant collections."""

from typing import Any

from pydantic import BaseModel, Field, model_validator

from .law import LawConfig

ALLOWED_QDRANT_OVERRIDES = frozenset({"collection_name"})
ALLOWED_ZAMMAD_OVERRIDES = frozenset({"knowledge_base_id", "category_ids", "rss_feed_token"})


class IndexTargetSettings(BaseModel):
    """Overrides for one indexing target.

    A target describes one Qdrant collection together with the Zammad
    knowledge base content and law sources that are indexed into it.
    Unspecified `qdrant` and `zammad` fields are inherited from the root
    configuration; `laws` are defined per target.
    """

    name: str = Field(description="Unique target name used for logging and validation.")
    qdrant: dict[str, Any] = Field(
        description="Qdrant setting overrides for this target, e.g. collection_name.",
        default_factory=dict,
    )
    zammad: dict[str, Any] = Field(
        description="Zammad setting overrides for this target, e.g. knowledge_base_id and category_ids.",
        default_factory=dict,
    )
    laws: list[LawConfig] = Field(
        description="Law sources to ingest into this target's collection.",
        default_factory=list,
    )

    @model_validator(mode="after")
    def _validate_unique_law_ids(self) -> "IndexTargetSettings":
        """Validate target-specific overrides and ensure unique law IDs."""
        unknown_qdrant = sorted(set(self.qdrant) - ALLOWED_QDRANT_OVERRIDES)
        if unknown_qdrant:
            raise ValueError(f"Target '{self.name}' has unsupported qdrant overrides: {', '.join(unknown_qdrant)}")
        unknown_zammad = sorted(set(self.zammad) - ALLOWED_ZAMMAD_OVERRIDES)
        if unknown_zammad:
            raise ValueError(f"Target '{self.name}' has unsupported zammad overrides: {', '.join(unknown_zammad)}")
        ids = [law.id for law in self.laws]
        duplicates = sorted({law_id for law_id in ids if ids.count(law_id) > 1})
        if duplicates:
            raise ValueError(f"Duplicate law ids in target '{self.name}': {', '.join(duplicates)}")
        return self
