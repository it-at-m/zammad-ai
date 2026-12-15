"""Triage configuration models and validation rules."""

from __future__ import annotations

import warnings
from enum import Enum
from string import Formatter
from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, Field, FilePath, model_validator

from .answer import FilePromptConfig, LangfusePromptConfig, StringPromptConfig
from .langfuse import LangfusePrompt


class TriageSettings(BaseModel):
    """Settings for triage categories, actions, rules, and prompts."""

    categories: list["Category"]
    no_category_name: str
    actions: list["Action"]
    no_action_name: str
    no_action_internal_note: str | None = Field(
        default=None,
        description="Internal note text to post when triage results in no action. When None, no internal note will be posted. Use the following variables in the note: {category} for the assigned category, {action} for the assigned action, and {reason} for the reason behind the triage decision.",
    )
    action_rules: list["ActionRule"]
    prompts: StringTriagePrompts | FileTriagePrompts | LangfuseTriagePrompts = Field(
        description="Prompts for the triage process. Can be provided as raw strings, file paths, or Langfuse prompt references. All prompts support Jinja2 templating automatically.",
        discriminator="type",
    )
    prompt_blocks: "TriagePromptBlocks | None" = Field(
        default=None,
        description=(
            "Block-based prompt structure (routing policy, per-category knowledge, examples) for the "
            "agent-loop classification prompt. Optional during the migration: the legacy triage chain "
            "keeps using `prompts`, while the agent prompt assembler prefers `prompt_blocks` when "
            "configured. When set, every configured category must have a matching category block; "
            "blocks without a matching category are ignored with a warning."
        ),
    )
    category_wrong_retry_confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Retry triage category mismatches only when confidence is below this threshold.",
    )

    _required_prompt_keys: ClassVar[set[str]] = {"categories", "examples", "role"}

    @staticmethod
    def _collect_named_items(items: list["Category"] | list["Action"]) -> tuple[set[str], list[str]]:
        names: set[str] = set()
        duplicates: list[str] = []

        for item in items:
            if item.name in names:
                duplicates.append(item.name)
            names.add(item.name)

        return names, duplicates

    @classmethod
    def _validate_references(
        cls, *, category_names: set[str], action_names: set[str], rules: list["ActionRule"]
    ) -> list[str]:
        errors: list[str] = []

        for rule in rules:
            if rule.category_name not in category_names:
                errors.append(
                    f"ActionRule.category_name '{rule.category_name}' must reference an existing category name: {sorted(category_names)}"
                )
            if rule.action_name not in action_names:
                errors.append(
                    f"ActionRule.action_name '{rule.action_name}' must reference an existing action name: {sorted(action_names)}"
                )
            if rule.conditions is not None:
                for condition in rule.conditions:
                    if condition.action_name not in action_names:
                        errors.append(
                            f"Condition.action_name '{condition.action_name}' must reference an existing action name: {sorted(action_names)}"
                        )

        return errors

    @classmethod
    def _validate_prompt_keys(
        cls, prompts: "StringTriagePrompts | FileTriagePrompts | LangfuseTriagePrompts"
    ) -> list[str]:
        missing_prompt_keys = sorted(cls._required_prompt_keys - set(prompts.prompt_map))
        if not missing_prompt_keys:
            return []

        return [
            f"Prompts of type '{prompts.type}' are missing required keys: {missing_prompt_keys}. Expected keys: {sorted(cls._required_prompt_keys)}"
        ]

    @model_validator(mode="after")
    def validate_configuration_integrity(self) -> "TriageSettings":
        """Validate cross-field consistency for categories, actions, rules, and prompts."""
        errors: list[str] = []

        # Validate that there is at least one category and one action, and that their names are unique
        if not self.categories:
            errors.append("At least one category must be provided")
        else:
            category_names, duplicate_category_names = self._collect_named_items(self.categories)
            if duplicate_category_names:
                errors.append(f"Category names must be unique. Duplicates found: {duplicate_category_names}")

        if not self.actions:
            errors.append("At least one action must be provided")
        else:
            action_names, duplicate_action_names = self._collect_named_items(self.actions)
            if duplicate_action_names:
                errors.append(f"Action names must be unique. Duplicates found: {duplicate_action_names}")

        category_names = {category.name for category in self.categories}
        action_names = {action.name for action in self.actions}

        # Validate that no_category_name and no_action_name reference existing category and action names
        if self.no_category_name not in category_names:
            errors.append(
                f"no_category_name '{self.no_category_name}' must reference one of the configured categories: {sorted(category_names)}"
            )

        if self.no_action_name not in action_names:
            errors.append(
                f"no_action_name '{self.no_action_name}' must reference one of the configured actions: {sorted(action_names)}"
            )

        # Validate that action rules reference existing category and action names, and that any conditions within the rules also reference existing action names
        errors.extend(
            self._validate_references(category_names=category_names, action_names=action_names, rules=self.action_rules)
        )

        # Validate that all StaticAnswer actions have a non-empty answer configured
        for action in self.actions:
            if action.type == ActionTypes.StaticAnswer and (action.answer is None or not action.answer.strip()):
                errors.append(f"Action '{action.name}' has type StaticAnswer but answer is None or empty")

        # Validate that prompts are properly configured based on their type
        errors.extend(self._validate_prompt_keys(self.prompts))

        # Validate that the block-based prompt structure covers every configured category
        if self.prompt_blocks is not None:
            missing_category_blocks = sorted(category_names - set(self.prompt_blocks.category_blocks))
            if missing_category_blocks:
                errors.append(
                    f"prompt_blocks.category_blocks is missing blocks for categories: {missing_category_blocks}"
                )
            orphan_category_blocks = sorted(set(self.prompt_blocks.category_blocks) - category_names)
            if orphan_category_blocks:
                warnings.warn(
                    f"prompt_blocks.category_blocks contains blocks without matching categories "
                    f"(orphans are ignored): {orphan_category_blocks}",
                    UserWarning,
                    stacklevel=2,
                )

        if errors:
            raise ValueError("Invalid triage configuration:\n- " + "\n- ".join(errors))

        return self

    @model_validator(mode="before")
    def validate_no_action_internal_note_variables(cls, values: dict) -> dict:
        """Validate that the no_action_internal_note only contains valid variables."""
        note: str | None = values.get("no_action_internal_note")
        if note is None:
            return values

        try:
            list(Formatter().parse(note))
        except ValueError as e:
            raise ValueError(f"no_action_internal_note has invalid format syntax: {e}")

        valid_variables = {"{category}", "{action}", "{reason}"}
        used_variables = {part for part in note.split() if part.startswith("{") and part.endswith("}")}
        invalid_variables = used_variables - valid_variables

        if invalid_variables:
            raise ValueError(
                f"no_action_internal_note contains invalid variables: {invalid_variables}. Valid variables are: {valid_variables}"
            )

        return values


class Category(BaseModel):
    """A triage category with a display name and identifier."""

    name: str
    auto_publish: bool = False


class ActionTypes(str, Enum):
    """Supported action execution types for triage outcomes."""

    AIAnswer = "AIAnswer"
    NoAction = "NoAction"
    StaticAnswer = "StaticAnswer"


class Action(BaseModel):
    """Action metadata associated with a triage result."""

    name: str
    description: str
    type: ActionTypes
    answer: str | None = None


class ActionRule(BaseModel):
    """Map a category to a default action with optional conditional overrides."""

    category_name: str
    action_name: str
    conditions: list["Condition"] | None = None


ConditionOperator = Literal["equals", "not_equals", "less", "less_equals", "greater", "greater_equals"]
ConditionField = Literal["processing_id", "days_since_request"]


class Condition(BaseModel):
    """Condition used to select a triage action."""

    priority: int
    field: "ConditionField"
    operator: "ConditionOperator"
    value: str | bool | int
    action_name: str


class ProcessingState(BaseModel):
    """Stored state used while evaluating processing-id rules."""

    operator: str
    datetime: str


TriagePrompt = Literal["categories", "examples", "role"]


class StringTriagePrompts(BaseModel):
    """Triage prompt templates provided as raw strings."""

    type: Literal["string"] = "string"
    prompt_map: dict[TriagePrompt, str] = Field(
        description="Prompts for the triage process as raw strings. The keys should be 'categories', 'examples', and 'role'.",
        default={
            "categories": "List of categories: {{categories}}",
            "examples": "Examples: {{examples}}",
            "role": "You are a helpful assistant that categorizes support requests into the above categories based on the content of the request.",
        },
    )


class FileTriagePrompts(BaseModel):
    """Triage prompt templates loaded from files."""

    type: Literal["file"] = "file"
    prompt_map: dict[TriagePrompt, FilePath] = Field(
        description="Prompts for the triage process as file paths. The files should contain the prompts as raw text. The keys should be 'categories', 'examples', and 'role'.",
    )


class LangfuseTriagePrompts(BaseModel):
    """Triage prompt references loaded from Langfuse."""

    type: Literal["langfuse"] = "langfuse"
    prompt_map: dict[TriagePrompt, "LangfusePrompt"] = Field(
        description="Prompts for the triage process as LangfusePrompt objects. The keys should be 'categories', 'examples', and 'role'.",
    )


TriagePromptBlockSource = Annotated[
    StringPromptConfig | FilePromptConfig | LangfusePromptConfig,
    Field(discriminator="type"),
]


class TriagePromptBlocks(BaseModel):
    """Block-based triage prompt structure for the agent-loop classification prompt.

    Replaces the legacy three-key prompt map with blocks split by concern: a shared
    routing policy, one knowledge block per category, and the few-shot examples.
    Each block independently supports the `string`, `file`, and `langfuse` sources.
    """

    policy: TriagePromptBlockSource = Field(
        description=(
            "Routing policy block: sender identification, intent-over-keywords rule, main-concern "
            "and specificity rules, confidence calibration, and the priority checklist."
        ),
    )
    examples: TriagePromptBlockSource = Field(
        description="Few-shot examples block with the curated example tickets.",
    )
    category_blocks: dict[str, TriagePromptBlockSource] = Field(
        description=(
            "Per-category knowledge blocks keyed by the exact category name from `triage.categories`. "
            "Every configured category requires a matching block; blocks without a matching category "
            "are ignored with a warning."
        ),
    )


TriageSettings.model_rebuild()
