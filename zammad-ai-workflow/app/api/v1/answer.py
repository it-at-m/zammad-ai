"""Version 1 answer endpoint for Zammad AI."""

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.agent.service import AgentService
from app.errors import AppError
from app.models.api_v1 import AnswerInput, AnswerOutput
from app.settings import ZammadAISettings, get_settings
from app.utils.logging import getLogger

from .errors import app_error_to_http, unexpected_error_to_http
from .utils import answer_payload_to_output, check_api_key, get_preparsed_text

logger = getLogger("zammad-ai.api.v1.answer")
settings: ZammadAISettings = get_settings()

header_scheme = HTTPBearer(auto_error=False)


def agent_dependency(request: Request) -> AgentService:
    """Retrieve the default AgentService instance from the usecase registry.

    Parameters:
        request (Request): FastAPI request whose application state contains the usecase registry.

    Returns:
        AgentService: The AgentService of the first configured usecase runtime.
    """
    registry = request.app.state.usecase_registry
    return next(iter(registry.runtimes.values())).agent_service


answer_router = APIRouter(
    tags=["answer"],
    prefix="/answer",
)


@answer_router.post(path="")
async def answer(
    input: AnswerInput,
    request: Request,
    service: AgentService = Depends(agent_dependency),
    credentials: HTTPAuthorizationCredentials | None = Depends(header_scheme),
) -> AnswerOutput:
    """Process an answer request and produce the agent's response based on the provided input.

    Parameters:
        input (AnswerInput): Request payload containing `ticket_id`, `category`, `action`, `text`, and `session_id` for generating an answer.

    Returns:
        AnswerOutput: The agent's response and any supporting documents.
    """
    if not check_api_key(credentials):
        logger.warning("Unauthorized answer request with invalid API key.")
        raise HTTPException(status_code=401, detail="Unauthorized")

    registry = request.app.state.usecase_registry
    if input.usecase:
        try:
            runtime = registry.get(input.usecase)
            service = runtime.agent_service
        except KeyError as e:
            raise HTTPException(status_code=422, detail="Unknown usecase") from e
    elif len(registry.runtimes) > 1:
        raise HTTPException(status_code=422, detail="usecase is required when multiple usecases are configured")
    else:
        runtime = next(iter(registry.runtimes.values()))

    try:
        # Preparse input text via the selected runtime's preparser when available
        user_text = get_preparsed_text(request, input.text, preparser_service=runtime.preparser_service)

        # Run the agentic loop in answer mode with the pre-resolved category and action
        # (replacing the GenAI parts of ActionService.get_answer).
        answer_result = await service.run_answer(
            category=input.category,
            action=input.action,
            text=user_text,
            session_id=input.session_id,
            ticket_id=input.ticket_id,
        )
        return answer_payload_to_output(answer_result.response)
    except AppError as e:
        logger.warning(f"Answer request failed with application error type {type(e).__name__}.", exc_info=True)
        raise app_error_to_http(e) from e
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Answer request failed with unexpected error.", exc_info=True)
        raise unexpected_error_to_http() from e
