r"""Parse prompt files with optional YAML frontmatter and resolve configured prompt sources."""

from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Any

from langfuse.model import PromptClient
from yaml import safe_load

from app.observe.langfuse import LangfuseClient, LangfuseError
from app.settings.answer import FilePromptConfig, LangfusePromptConfig, PromptSourceConfig, StringPromptConfig
from app.settings.langfuse import LangfusePrompt
from app.utils.logging import getLogger

logger: Logger = getLogger("zammad-ai.utils.prompts")


@dataclass(slots=True, frozen=True)
class ResolvedPrompt:
    """A prompt resolved from its configured source.

    Attributes:
        content (str): The prompt text.
        version (int | None): Langfuse prompt version when the source is Langfuse; None otherwise.
        langfuse_prompt (PromptClient | None): Langfuse prompt reference for trace linkage;
            only set for Langfuse sources.
    """

    content: str
    version: int | None = None
    langfuse_prompt: PromptClient | None = None


def resolve_prompt_source(
    source: str | Path | LangfusePrompt,
    *,
    langfuse_client: LangfuseClient | None = None,
) -> ResolvedPrompt:
    """Resolve a single prompt from a string, a file path, or a Langfuse reference.

    Parameters:
        source (str | Path | LangfusePrompt): The prompt source. A `str` is used as raw
            prompt content, a `Path` (including pydantic `FilePath`) is loaded from disk
            via `load_prompt`, and a `LangfusePrompt` is fetched from Langfuse.
        langfuse_client (LangfuseClient | None): Client used to fetch Langfuse prompts;
            required only when `source` is a `LangfusePrompt`.

    Returns:
        ResolvedPrompt: The prompt content, its Langfuse version when fetched from
        Langfuse (else None), and the Langfuse prompt reference for trace linkage
        (only for Langfuse sources).

    Raises:
        LangfuseError: If a Langfuse prompt must be fetched but no client is provided,
            or the fetch fails.
        FileNotFoundError: If a file source does not exist.
        ValueError: If the source type is unsupported.
    """
    match source:
        case LangfusePrompt():
            if langfuse_client is None:
                raise LangfuseError("Langfuse client is required to fetch prompts from Langfuse.")
            content, version, langfuse_prompt = langfuse_client.get_prompt_with_reference(
                prompt_name=source.name,
                prompt_label=source.label,
                prompt_version=source.version,
            )
            return ResolvedPrompt(content=content, version=version, langfuse_prompt=langfuse_prompt)
        case Path():
            return ResolvedPrompt(content=load_prompt(source))
        case str():
            return ResolvedPrompt(content=source)
        case _:
            raise ValueError(f"Unsupported prompt source type: {type(source).__name__}")


def resolve_prompt_config(
    source: PromptSourceConfig,
    *,
    langfuse_client: LangfuseClient | None = None,
) -> ResolvedPrompt:
    """Resolve a configured prompt source (`string`, `file`, or `langfuse`) to its content.

    Parameters:
        source (PromptSourceConfig): The configured prompt source model.
        langfuse_client (LangfuseClient | None): Client used to fetch Langfuse prompts;
            required only when `source` is a `LangfusePromptConfig`.

    Returns:
        ResolvedPrompt: The prompt content, its Langfuse version when fetched from
        Langfuse (else None), and the Langfuse prompt reference for trace linkage
        (only for Langfuse sources). Jinja2 rendering is the consumer's concern and
        is deliberately not performed here.

    Raises:
        LangfuseError: If a Langfuse prompt must be fetched but no client is provided,
            or the fetch fails.
        FileNotFoundError: If a file source does not exist.
        ValueError: If the source type is unsupported.
    """
    match source:
        case StringPromptConfig():
            return ResolvedPrompt(content=source.prompt)
        case FilePromptConfig():
            return ResolvedPrompt(content=load_prompt(source.prompt))
        case LangfusePromptConfig():
            return resolve_prompt_source(source.prompt, langfuse_client=langfuse_client)
        case _:
            raise ValueError(f"Unsupported prompt source config type: {type(source).__name__}")


def extract_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    r"""Extract YAML frontmatter and remaining content from markdown text.

    Frontmatter must be delimited by `---` at the start of the file.
    If no frontmatter is present, returns empty dict and the full content.

    Args:
        content: The full content string (potentially with frontmatter)

    Returns:
        Tuple of (frontmatter_dict, remaining_prompt_text).
        If no frontmatter found, frontmatter_dict will be empty.

    Examples:
        >>> text = "---\\nversion: 1\\n---\\nPrompt content"
        >>> metadata, prompt = extract_frontmatter(text)
        >>> metadata
        {'version': 1}
        >>> prompt
        'Prompt content'

        >>> text = "Just prompt text"
        >>> metadata, prompt = extract_frontmatter(text)
        >>> metadata
        {}
        >>> prompt
        'Just prompt text'
    """
    content = content.lstrip()

    # Check if content starts with frontmatter delimiter
    if not content.startswith("---"):
        return {}, content

    # Find the end of frontmatter (second `---`)
    remaining: str = content[3:].lstrip("\n")
    lines: list[str] = remaining.split("\n")

    end_index: int | None = None
    for i, line in enumerate(lines):
        if line.strip() == "---":
            end_index = i
            break

    if end_index is None:
        # No closing delimiter found, treat entire content as prompt
        return {}, content

    # Extract frontmatter and remaining content
    frontmatter_text: str = "\n".join(lines[:end_index]).strip()
    prompt_text: str = "\n".join(lines[end_index + 1 :]).lstrip("\n")

    # Parse YAML frontmatter
    metadata: dict[str, Any] = {}
    if frontmatter_text:
        try:
            metadata = safe_load(frontmatter_text) or {}
        except Exception:
            logger.warning("Failed to parse YAML frontmatter.", exc_info=True)

    return metadata, prompt_text


def load_prompt(file_path: Path | str) -> str:
    """Load a prompt file and remove any leading YAML frontmatter.

    Parameters:
        file_path (Path | str): Path to the prompt file; may be a string or Path.

    Returns:
        The prompt text excluding any YAML frontmatter, with leading and trailing whitespace removed.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    content: str = path.read_text(encoding="utf-8")
    _, prompt_text = extract_frontmatter(content)

    return prompt_text.strip()
