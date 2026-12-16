"""Separate Gradio frontend for Sachbearbeiter feedback on Langfuse traces."""

from collections.abc import Callable, Mapping
from json import load
from logging import Logger
from pathlib import Path
from secrets import compare_digest
from typing import Literal

import gradio as gr
from pydantic import AliasChoices, BaseModel, Field, ValidationError, field_validator

from app.observe.langfuse import LangfuseClient, LangfuseError
from app.settings import FrontendSettings
from app.utils.logging import getLogger
from app.utils.token import compute_feedback_token

logger: Logger = getLogger("zammad-ai.frontend.feedback")
LOCALE_DIRECTORY = Path(__file__).with_name("locales")


def _load_translations(language: Literal["de", "en"]) -> dict[str, str]:
    """Load the selected feedback frontend translation catalog."""
    with (LOCALE_DIRECTORY / f"{language}.json").open(encoding="utf-8") as locale_file:
        return load(locale_file)


class FeedbackSubmission(BaseModel):
    """Validate feedback values received from the browser."""

    thumbs: Literal["up", "down"]
    comment: str = Field(max_length=2_000)
    user_name: str | None = Field(default=None, max_length=100)


class FeedbackRequestQueryParams(BaseModel):
    """Validate query parameters required for feedback access."""

    trace_id: str | None = Field(default=None, max_length=255)
    access_key: str | None = Field(default=None, validation_alias=AliasChoices("key", "token"), max_length=255)

    @field_validator("trace_id", "access_key")
    @classmethod
    def _validate_non_blank_value(cls, value: str | None) -> str | None:
        if value is None:
            return None

        normalized_value = value.strip()
        if not normalized_value:
            raise ValueError("query parameter must not be blank")

        return normalized_value


def _request_query_params(request: gr.Request | None) -> Mapping[str, str]:
    if request is None:
        return {}

    underlying_request = getattr(request, "request", None) or request
    query_params = getattr(underlying_request, "query_params", None)
    if query_params is None:
        return {}

    try:
        return {str(key): str(value) for key, value in query_params.items()}
    except Exception:
        return {}


def _resolve_feedback_request(
    request: gr.Request | None,
    access_key_configured: bool,
    translations: Mapping[str, str],
) -> tuple[bool, str, FeedbackRequestQueryParams | None]:
    """Resolve validated request query parameters and configuration."""
    try:
        query_params = FeedbackRequestQueryParams.model_validate(_request_query_params(request))
    except ValidationError:
        logger.warning("Invalid feedback request query parameters", exc_info=True)
        return False, translations["error.feedback_invalid"], None

    if not access_key_configured:
        return False, translations["error.access_key_not_configured"], None

    if query_params.trace_id is None:
        return False, translations["error.trace_id_missing"], None

    if query_params.access_key is None:
        return False, translations["error.access_key_missing"], None

    return True, "", query_params


def _resolve_score_name(
    trace_tags: list[str] | None,
    default_score_name: str,
    score_names: Mapping[str, str] | None,
) -> str:
    """Resolve the feedback score name for a trace from its usecase tag.

    Parameters:
        trace_tags (list[str] | None): Tags of the trace; the usecase name is carried as a tag.
        default_score_name (str): Score name used when no tag matches a configured usecase.
        score_names (Mapping[str, str] | None): Mapping from usecase name to score name.

    Returns:
        str: The score name configured for the trace's usecase, or the default score name.
    """
    for tag in trace_tags or []:
        score_name = (score_names or {}).get(tag)
        if score_name:
            return score_name
    return default_score_name


def _resolve_access_key(
    trace_tags: list[str] | None,
    default_access_key: str | None,
    access_keys: Mapping[str, str] | None,
) -> str | None:
    """Resolve the feedback token salt for a trace from its usecase tag.

    Parameters:
        trace_tags (list[str] | None): Tags of the trace; the usecase name is carried as a tag.
        default_access_key (str | None): Salt used when no tag matches a configured usecase.
        access_keys (Mapping[str, str] | None): Mapping from usecase name to token salt.

    Returns:
        str | None: The salt configured for the trace's usecase, or the default salt.
    """
    for tag in trace_tags or []:
        access_key = (access_keys or {}).get(tag)
        if access_key:
            return access_key
    return default_access_key


def _load_feedback_trace(
    request: gr.Request | None,
    lf_factory: Callable[[], LangfuseClient],
    default_access_key: str | None,
    default_score_name: str,
    translations: Mapping[str, str],
    score_names: Mapping[str, str] | None = None,
    access_keys: Mapping[str, str] | None = None,
) -> tuple[str, str, str, str]:
    """Resolve validated request query parameters and load the trace for feedback."""
    authorized, status, query_params = _resolve_feedback_request(
        request=request,
        access_key_configured=default_access_key is not None or bool(access_keys),
        translations=translations,
    )
    if not authorized or query_params is None:
        return "", "", "", status

    trace_id = query_params.trace_id
    provided_key = query_params.access_key
    assert trace_id is not None
    assert provided_key is not None

    try:
        lf = lf_factory()
    except Exception:
        logger.warning("Failed to create Langfuse client", exc_info=True)
        return "", "", "", translations["error.trace_load_failed"]

    # Load IO first; if the trace is invalid, report that regardless of token
    try:
        inp, out, used_documents, trace_tags = lf.get_trace_io(trace_id=trace_id)
    except LangfuseError:
        logger.warning("Invalid trace id while loading feedback trace", exc_info=True)
        return "", "", "", translations["error.trace_not_found"]
    except Exception:
        logger.warning("Failed to load trace", exc_info=True)
        return "", "", "", translations["error.trace_load_failed"]

    score_name = _resolve_score_name(
        trace_tags=trace_tags,
        default_score_name=default_score_name,
        score_names=score_names,
    )
    access_key = _resolve_access_key(
        trace_tags=trace_tags,
        default_access_key=default_access_key,
        access_keys=access_keys,
    )
    if access_key is None:
        return "", "", "", translations["error.access_key_not_configured"]

    # Verify per-link token from URL query parameter (key/token)
    expected_token = compute_feedback_token(inp or "", (out or trace_id), access_key)

    if not compare_digest(provided_key, expected_token):
        return "", "", "", translations["error.access_key_invalid"]

    try:
        if lf.has_score(trace_id=trace_id, score_name=score_name):
            return "", "", "", translations["status.feedback_exists"]
    except Exception:
        logger.warning("Failed to check existing score while loading feedback trace", exc_info=True)
        return "", "", "", translations["error.trace_load_failed"]

    return inp or "", out or "", used_documents or "", translations["status.trace_loaded"]


def _submit_feedback(
    request: gr.Request | None,
    lf_factory: Callable[[], LangfuseClient],
    default_access_key: str | None,
    default_score_name: str,
    thumbs: str,
    comment: str,
    user_name: str | None,
    tags: list[str] | None,
    allowed_tags: list[str],
    translations: Mapping[str, str],
    score_names: Mapping[str, str] | None = None,
    access_keys: Mapping[str, str] | None = None,
) -> str:
    authorized, status, query_params = _resolve_feedback_request(
        request=request,
        access_key_configured=default_access_key is not None or bool(access_keys),
        translations=translations,
    )
    if not authorized or query_params is None:
        return status

    trace_id = query_params.trace_id
    provided_key = query_params.access_key
    assert trace_id is not None
    assert provided_key is not None

    try:
        submission: FeedbackSubmission = FeedbackSubmission.model_validate(
            {"thumbs": thumbs, "comment": comment.strip(), "user_name": user_name}
        )
    except ValidationError:
        logger.warning("Invalid feedback submission", exc_info=True)
        return translations["error.feedback_invalid"]

    if not submission.comment:
        raise gr.Error(translations["error.feedback_comment_required"])

    # Load IO to compute expected token
    try:
        lf = lf_factory()
        inp, out, _, trace_tags = lf.get_trace_io(trace_id=trace_id)
    except LangfuseError:
        logger.warning("Invalid trace id while storing feedback", exc_info=True)
        return translations["error.trace_not_found"]
    except Exception:
        logger.exception("Failed to load trace for feedback submit")
        return translations["error.feedback_save_failed"]

    score_name = _resolve_score_name(
        trace_tags=trace_tags,
        default_score_name=default_score_name,
        score_names=score_names,
    )
    access_key = _resolve_access_key(
        trace_tags=trace_tags,
        default_access_key=default_access_key,
        access_keys=access_keys,
    )
    if access_key is None:
        return translations["error.access_key_not_configured"]

    # Verify per-link token from URL query parameter (key/token)
    expected_token = compute_feedback_token(inp or "", (out or trace_id), access_key)
    if not compare_digest(provided_key, expected_token):
        return translations["error.access_key_invalid"]

    # Enforce single evaluation per trace/score
    try:
        if lf.has_score(trace_id=trace_id, score_name=score_name):
            return translations["status.feedback_exists"]
    except Exception:
        logger.warning("Failed to check existing score before storing feedback", exc_info=True)
        return translations["error.feedback_save_failed"]

    try:
        # Use provided user name/initials if given, else default label
        user_meta: str = (submission.user_name or "").strip() or "sachbearbeiter"
        selected_tags = [tag for tag in tags or [] if tag in allowed_tags]
        lf.attach_evaluation_to_trace(
            trace_id=trace_id,
            thumbs_up=submission.thumbs == "up",
            comment=submission.comment,
            user=user_meta,
            tags=selected_tags,
            score_name=score_name,
        )
        return translations["status.feedback_saved"]
    except LangfuseError:
        logger.warning("Invalid trace id while storing feedback", exc_info=True)
        return translations["error.trace_not_found"]
    except Exception:
        logger.exception("Failed to attach evaluation to trace")
        return translations["error.feedback_save_failed"]


def build_feedback_frontend(
    settings: FrontendSettings,
    langfuse_client_factory: Callable[[], LangfuseClient] | None = None,
    feedback_score_names: Mapping[str, str] | None = None,
    feedback_salts: Mapping[str, str] | None = None,
) -> gr.Blocks:
    """Build a compact Gradio UI mounted separately for feedback collection.

    Parameters:
        settings (FrontendSettings): Feedback frontend configuration.
        langfuse_client_factory (Callable[[], LangfuseClient] | None): Factory used to
            create a Langfuse client per request; defaults to `LangfuseClient`. Each
            open feedback page gets its own client instead of sharing one app-global
            instance across all sessions.
        feedback_score_names (Mapping[str, str] | None): Optional mapping from usecase
            name to the Langfuse score name used for its feedback. The usecase is read
            from the trace's usecase tag; traces without a matching tag fall back to
            `settings.feedback.score_name`.
        feedback_salts (Mapping[str, str] | None): Optional mapping from usecase name
            to the token salt used for its feedback links. The usecase is read from
            the trace's usecase tag; traces without a matching tag fall back to
            `settings.feedback.salt`.
    """
    client_factory = langfuse_client_factory or LangfuseClient
    configured_salt = settings.feedback.salt
    default_access_key = configured_salt.get_secret_value() if configured_salt is not None else None
    if not default_access_key:
        default_access_key = None
    default_score_name = settings.feedback.score_name
    score_names = dict(feedback_score_names or {})
    access_keys = dict(feedback_salts or {})
    allowed_tags = settings.feedback.tags
    translations = _load_translations(settings.feedback.language)

    def load_feedback(request: gr.Request | None = None):
        input_text, output_text, used_documents, result = _load_feedback_trace(
            request=request,
            lf_factory=client_factory,
            default_access_key=default_access_key,
            default_score_name=default_score_name,
            score_names=score_names,
            access_keys=access_keys,
            translations=translations,
        )
        if result == translations["status.trace_loaded"]:
            return input_text, output_text, used_documents, gr.update(visible=True), gr.update(visible=False), ""
        return "", "", "", gr.update(visible=False), gr.update(visible=True), result

    def submit_feedback(
        thumbs: str,
        comment: str,
        user_name: str | None,
        tags: list[str] | None,
        request: gr.Request | None = None,
    ) -> str:
        return _submit_feedback(
            request=request,
            lf_factory=client_factory,
            default_access_key=default_access_key,
            default_score_name=default_score_name,
            score_names=score_names,
            access_keys=access_keys,
            thumbs=thumbs,
            comment=comment,
            user_name=user_name,
            tags=tags,
            allowed_tags=allowed_tags,
            translations=translations,
        )

    def submit_feedback_up(
        comment: str,
        user_name: str | None,
        tags: list[str] | None,
        request: gr.Request | None = None,
    ) -> str:
        return submit_feedback("up", comment, user_name, tags, request)

    def submit_feedback_down(
        comment: str,
        user_name: str | None,
        tags: list[str] | None,
        request: gr.Request | None = None,
    ) -> str:
        return submit_feedback("down", comment, user_name, tags, request)

    def display_submission_result(result: str):
        if result == translations["status.feedback_saved"]:
            return gr.update(visible=False), gr.update(visible=False), "", gr.update(visible=True)
        return gr.update(visible=False), gr.update(visible=True), result, gr.update(visible=False)

    with gr.Blocks(title=translations["ui.page_title"]) as feedback_app:
        with gr.Column(visible=False) as error_page:
            gr.Markdown(translations["ui.error_title"])
            error_message = gr.Markdown()

        with gr.Column(visible=False) as success_page:
            gr.Markdown(translations["ui.success_title"])
            gr.Markdown(translations["ui.success_message"])

        with gr.Column(visible=False) as feedback_page:
            gr.Markdown(f"# {translations['ui.page_title']}")

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown(translations["ui.input_label"])
                    input_box = gr.Textbox(
                        label="", interactive=False, lines=20, placeholder=translations["ui.input_placeholder"]
                    )
                with gr.Column(scale=1):
                    gr.Markdown(translations["ui.output_label"])
                    output_box = gr.Textbox(
                        label="", interactive=False, lines=20, placeholder=translations["ui.output_placeholder"]
                    )
                    gr.Markdown(translations["ui.used_documents_label"])
                    used_documents = gr.Markdown(
                        value="",
                    )
            with gr.Row():
                feedback_comment = gr.Textbox(
                    label=translations["ui.comment_label"],
                    lines=3,
                    placeholder=translations["ui.comment_placeholder"],
                )
                feedback_user = gr.Textbox(
                    label=translations["ui.user_label"],
                    lines=1,
                    placeholder=translations["ui.user_placeholder"],
                    visible=False,
                )  # hidden for now, can be enabled if needed

            feedback_tags = gr.CheckboxGroup(
                choices=allowed_tags,
                label=translations["ui.tags_label"],
                visible=bool(allowed_tags),
            )

            with gr.Row():
                thumbs_up = gr.Button("👍 " + translations["ui.thumbs_up"], variant="secondary")
                thumbs_down = gr.Button("👎 " + translations["ui.thumbs_down"], variant="secondary")

        submission_result = gr.State("")

        feedback_app.load(
            fn=load_feedback,
            outputs=[input_box, output_box, used_documents, feedback_page, error_page, error_message],
            concurrency_limit=None,
        )
        # Thumbs up submission
        (
            thumbs_up.click(
                fn=submit_feedback_up,
                inputs=[feedback_comment, feedback_user, feedback_tags],
                outputs=[submission_result],
            ).then(
                fn=display_submission_result,
                inputs=[submission_result],
                outputs=[feedback_page, error_page, error_message, success_page],
            )
        )
        # Thumbs down submission
        (
            thumbs_down.click(
                fn=submit_feedback_down,
                inputs=[feedback_comment, feedback_user, feedback_tags],
                outputs=[submission_result],
            ).then(
                fn=display_submission_result,
                inputs=[submission_result],
                outputs=[feedback_page, error_page, error_message, success_page],
            )
        )

    return feedback_app
