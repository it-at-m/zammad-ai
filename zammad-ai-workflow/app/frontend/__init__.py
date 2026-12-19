"""Frontend integration package for the optional Gradio UI."""

from .feedback_ui import build_feedback_frontend
from .integration import mount_feedback_frontend, mount_frontend
from .ui import FrontendResult, build_frontend, process_ticket

__all__: list[str] = [
    "FrontendResult",
    "build_frontend",
    "mount_frontend",
    "process_ticket",
    "build_feedback_frontend",
    "mount_feedback_frontend",
]
