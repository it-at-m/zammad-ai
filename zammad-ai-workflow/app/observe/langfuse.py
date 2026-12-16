"""Langfuse client helpers for observability and prompt retrieval."""

from logging import Logger
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langfuse.model import PromptClient, TextPromptClient

from app.models.answer import AnswerCandidate, DocumentDict
from app.utils.logging import getLogger

logger: Logger = getLogger(name="zammad-ai.observe.observer")


def generate_session_id() -> str:
    """Generate a unique session ID for Langfuse tracing.

    Returns:
        session_id (str): A newly generated UUID4-based session identifier.
    """
    return str(uuid4())


class LangfuseError(Exception):
    """Raised when Langfuse client encounters an error."""

    pass


class LangfuseClient:
    """Client for interacting with Langfuse to fetch prompts and build RunnableConfig with Langfuse callbacks."""

    def __init__(self, tags: list[str] | None = None) -> None:
        """Initialize the LangfuseClient with a callback handler and Langfuse client.

        Creates a new CallbackHandler used for Runnable callbacks and instantiates a Langfuse client.
        The Langfuse client is expected to be configured externally (for example via environment variables or other application configuration).

        Parameters:
            tags (list[str] | None): Tags applied to every trace created through this client,
                for example the usecase name to make traces filterable by usecase in Langfuse.
        """
        self.tags: list[str] = [tag for tag in (tags or []) if tag]
        self.langfuse_handler: CallbackHandler = CallbackHandler()
        self.langfuse: Langfuse = Langfuse()  # Assumes Langfuse is configured via environment variables or other means

    def get_prompt(
        self,
        prompt_name: str,
        prompt_label: str = "production",
        prompt_version: int | None = None,
    ) -> tuple[str, int]:
        """Retrieve a prompt template from Langfuse by name and label.

        Parameters:
            prompt_name (str): Name of the prompt to fetch.
            prompt_label (str): Label of the prompt to fetch (default: "production").
            prompt_version (int | None): Explicit version of the prompt to fetch.

        Returns:
            tuple[str, int]: A tuple containing the text content of the fetched prompt template and its version.

        Raises:
            LangfuseError: If fetching the prompt from Langfuse fails for any reason or if the returned prompt is not a string.
        """
        logger.debug(
            f"Fetching Langfuse prompt '{prompt_name}' with label '{prompt_label}' and version '{prompt_version}'."
        )
        try:
            if prompt_version is not None:
                res: TextPromptClient = self.langfuse.get_prompt(name=prompt_name, version=prompt_version)
            else:
                res = self.langfuse.get_prompt(name=prompt_name, label=prompt_label)
            if not isinstance(res.prompt, str):
                raise LangfuseError(f"Prompt '{prompt_name}' is not of type text.")
            return res.prompt, res.version
        except Exception as e:
            if isinstance(e, LangfuseError):
                raise e
            logger.error(
                f"Failed to fetch Langfuse prompt '{prompt_name}' with label '{prompt_label}' and version '{prompt_version}'",
                exc_info=True,
            )
            raise LangfuseError(
                f"Failed to fetch Langfuse prompt '{prompt_name}' with label '{prompt_label}' and version '{prompt_version}'."
            ) from e

    def get_prompt_reference(
        self,
        prompt_name: str,
        prompt_label: str = "production",
        prompt_version: int | None = None,
    ) -> PromptClient:
        """Retrieve a Langfuse prompt object for trace linkage."""
        try:
            if prompt_version is not None:
                return self.langfuse.get_prompt(name=prompt_name, version=prompt_version)
            return self.langfuse.get_prompt(name=prompt_name, label=prompt_label)
        except Exception as e:
            if isinstance(e, LangfuseError):
                raise e
            logger.error(
                f"Failed to fetch Langfuse prompt reference '{prompt_name}' with label '{prompt_label}' and version '{prompt_version}'",
                exc_info=True,
            )
            raise LangfuseError(
                f"Failed to fetch Langfuse prompt reference '{prompt_name}' with label '{prompt_label}' and version '{prompt_version}'."
            ) from e

    def get_prompt_with_reference(
        self,
        prompt_name: str,
        prompt_label: str = "production",
        prompt_version: int | None = None,
    ) -> tuple[str, int, PromptClient]:
        """Retrieve both the prompt text and the Langfuse prompt object."""
        try:
            if prompt_version is not None:
                res: TextPromptClient = self.langfuse.get_prompt(name=prompt_name, version=prompt_version)
            else:
                res = self.langfuse.get_prompt(name=prompt_name, label=prompt_label)
            return res.prompt, res.version, res
        except Exception as e:
            if isinstance(e, LangfuseError):
                raise e
            logger.error(
                f"Failed to fetch Langfuse prompt '{prompt_name}' with label '{prompt_label}' and version '{prompt_version}'",
                exc_info=True,
            )
            raise LangfuseError(
                f"Failed to fetch Langfuse prompt '{prompt_name}' with label '{prompt_label}' and version '{prompt_version}'."
            ) from e

    def build_config(
        self,
        session_id: str | None = None,
        langfuse_prompt: PromptClient | None = None,
        run_name: str | None = None,
        trace_id: str | None = None,
    ) -> RunnableConfig:
        """Build a RunnableConfig with Langfuse callbacks and trace metadata.

        Parameters:
            session_id (str | None): Session ID to include in metadata; if None a new UUID4-based session ID is generated.
            langfuse_prompt (PromptClient | None): Optional Langfuse prompt reference.
                With the custom callback handler, nested LangChain generations can
                link this prompt to the current trace.
            run_name (str | None): Optional LangChain run name; used as the trace
                tree name of the invoked chain (for example `categorize_ticket`)
                instead of the generic runnable name.

        Returns:
            RunnableConfig: Config with `callbacks` containing the Langfuse callback handler and `metadata`
                containing `"langfuse_session_id"` set to the session ID and `"langfuse_tags"`
                set to the tags configured on this client (for example the usecase name).

                When the call happens inside an already traced LangChain run (a
                LangGraph node, tool, or middleware), the callbacks are omitted so
                LangChain inherits the parent run's callbacks and the invocation
                nests into the current trace instead of starting a separate one.
        """
        if session_id is None:
            session_id = generate_session_id()

        metadata: dict[str, object] = {
            "langfuse_session_id": session_id,
        }
        if self.tags:
            metadata["langfuse_tags"] = list(self.tags)
        if langfuse_prompt is not None:
            metadata["langfuse_prompt"] = langfuse_prompt

        config: RunnableConfig = RunnableConfig(metadata=metadata)
        if run_name is not None:
            config["run_name"] = run_name

        ambient_config = var_child_runnable_config.get()
        if ambient_config is not None and ambient_config.get("callbacks") is not None:
            # Nested inside a traced parent run: keep the parent's callbacks so
            # this call becomes a child span of the current trace.
            return config

        # A graph invocation gets its own handler and a caller-provided trace id,
        # so concurrent requests never read a shared handler's last trace id.
        config["callbacks"] = [
            CallbackHandler(trace_context={"trace_id": trace_id}) if trace_id is not None else self.langfuse_handler
        ]
        return config

    def attach_evaluation_to_trace(
        self,
        trace_id: str,
        thumbs_up: bool,
        comment: str | None = None,
        user: str | None = None,
        tags: list[str] | None = None,
        score_name: str = "thumbs",
    ) -> None:
        """Attach a simple thumbs-up/thumbs-down evaluation to an existing Langfuse trace.

        This uses the server-side Langfuse client (secret key) to create a score
        on the given `trace_id`. The frontend must NOT supply any secret; all
        writes happen with the server's configured Langfuse credentials.

        Parameters:
            trace_id: Langfuse trace id (32 hex chars)
            thumbs_up: True for positive (stored as BOOLEAN 1), False for negative (0)
            comment: Optional short text comment to attach to the score
            user: Optional user id or name to store in score metadata
            tags: Optional predefined tags to store as individual categorical scores
        """
        try:
            value = 1.0 if thumbs_up else 0.0
            metadata = {"user": user} if user is not None else None
            self.langfuse.create_score(
                name=score_name,
                value=value,
                trace_id=trace_id,
                data_type="BOOLEAN",
                comment=comment,
                metadata=metadata,
            )

            for tag in tags or []:
                self.langfuse.create_score(
                    name="tags",
                    value=tag,
                    trace_id=trace_id,
                    data_type="CATEGORICAL",
                    metadata=metadata,
                )

            logger.info(f"Attached evaluation to trace {trace_id}: thumbs_up={thumbs_up}")
        except Exception as e:
            logger.error("Failed to attach evaluation to Langfuse trace.", exc_info=True)
            raise LangfuseError("Failed to attach evaluation to Langfuse trace.") from e

    def has_score(self, trace_id: str, score_name: str) -> bool:
        """Return True if a score with the given name already exists on the trace."""
        try:
            trace = self.langfuse.api.trace.get(trace_id=trace_id, fields="scores")
            try:
                data = trace.dict() if hasattr(trace, "dict") else dict(trace)
            except Exception:
                data = {}
            scores = data.get("scores") if isinstance(data, dict) else None
            if not isinstance(scores, list):
                return False
            for s in scores:
                try:
                    name = s.get("name") if isinstance(s, dict) else getattr(s, "name", None)
                    if name == score_name:
                        return True
                except Exception:
                    continue
            return False
        except Exception as e:
            logger.warning("Failed to check existing scores on trace.", exc_info=True)
            raise LangfuseError("Failed to check existing scores on trace.") from e

    def get_trace_io(self, trace_id: str) -> tuple[str | None, str | None, str | None, list[str]]:
        """Fetch a trace and try to extract a representative input/output pair and its tags.

        Returns a tuple (input, output, used_documents, tags) where values may be None or empty if not found.
        The tags allow callers to resolve trace attributes such as the usecase name.
        """
        try:
            trace = self.langfuse.api.trace.get(trace_id=trace_id, fields="core,io")
            try:
                trace_dict = trace.dict() if hasattr(trace, "dict") else dict(trace)
            except Exception:
                trace_dict = {}

            def _nested_get(d, *keys, default=""):
                if not isinstance(d, dict):
                    return default
                for k in keys:
                    if not isinstance(d, dict) or k not in d:
                        return default
                    d = d[k]
                return d or default

            input_data = trace_dict.get("input") if isinstance(trace_dict, dict) else None
            if isinstance(input_data, str):
                inp_str: str = input_data
            else:
                inp_str = str(_nested_get(input_data, "kwargs", "user_text")) if input_data is not None else ""

            tags_data = trace_dict.get("tags") if isinstance(trace_dict, dict) else None
            tags: list[str] = [str(tag) for tag in tags_data] if isinstance(tags_data, list) else []

            output_data = trace_dict.get("output") if isinstance(trace_dict, dict) else None
            if isinstance(output_data, str):
                subject: str = ""
                response: str = output_data
                documents_data: list[DocumentDict] = []
            else:
                output_payload: object | None = output_data
                if isinstance(output_data, dict) and isinstance(output_data.get("response"), dict):
                    output_payload = output_data["response"]
                answer_data: AnswerCandidate | None = (
                    AnswerCandidate.model_validate(output_payload) if output_payload is not None else None
                )
                subject = (
                    str(answer_data.subject) if answer_data is not None and answer_data.subject is not None else ""
                )
                response = str(answer_data.response) if answer_data is not None else ""
                documents_data = answer_data.documents if answer_data is not None else []
            used_documents: str = ""
            for doc in documents_data:
                if doc.url:
                    used_documents += "- [" + doc.title + "](" + doc.url + ")\n"
                else:
                    used_documents += "- " + doc.title + "\n"
            out_str: str = (subject + "\n\n" + response) if subject and response else (subject or response or "")
            out_str = out_str.replace("<br>", "\n").strip()

            logger.debug(
                "Extracted trace input/output for trace_id %s: input=%s, output=%s",
                trace_id,
                inp_str,
                out_str,
            )
            return inp_str, out_str, used_documents, tags
        except Exception as e:
            logger.warning(f"Failed to fetch trace {trace_id}", exc_info=True)
            raise LangfuseError(f"Failed to fetch trace {trace_id}") from e
