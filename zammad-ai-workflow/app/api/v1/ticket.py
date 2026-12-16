"""Version 1 ticket endpoint for Zammad AI: triage and answer in one pipeline run."""

from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.agent.service import AgentService
from app.errors import AppError
from app.models.api_v1 import TicketInput, TicketOutput
from app.settings import ZammadAISettings, get_settings
from app.utils.logging import getLogger

from .errors import app_error_to_http, unexpected_error_to_http
from .utils import answer_payload_to_output, check_api_key

logger = getLogger("zammad-ai.api.v1.ticket")
settings: ZammadAISettings = get_settings()

header_scheme = HTTPBearer(auto_error=False)


def ticket_dependency(request: Request) -> AgentService:
    """Retrieve the default AgentService instance from the usecase registry.

    Parameters:
        request (Request): FastAPI request whose application state contains the usecase registry.

    Returns:
        AgentService: The AgentService of the first configured usecase runtime.
    """
    registry = request.app.state.usecase_registry
    return next(iter(registry.runtimes.values())).agent_service


ticket_router = APIRouter(
    tags=["ticket"],
    prefix="/ticket",
)


@ticket_router.post(path="")
async def ticket(
    input: TicketInput,
    request: Request,
    service: AgentService = Depends(ticket_dependency),
    credentials: HTTPAuthorizationCredentials | None = Depends(header_scheme),
) -> TicketOutput:
    """Process a ticket text through the full agentic pipeline in one run.

    Runs the same graph as the Kafka and polling perimeter: the agent loop routes
    the request, retrieves knowledge, and submits an answer; the fixed judge,
    format, and response-guardrail nodes finish the run. Unlike calling
    `/api/v1/triage` and `/api/v1/answer` in sequence, the loop runs only once.

    Parameters:
        input (TicketInput): Request payload containing `text` and an optional `session_id`
            for retry continuity; the text is preparsed by the facade like the Kafka path.

    Returns:
        TicketOutput: The triage outcome (category, action, reasoning, confidence)
        and the final answer payload with its supporting documents.
    """
    if not check_api_key(credentials):
        logger.warning("Unauthorized ticket request with invalid API key.")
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
        if not input.session_id:
            input.session_id = str(uuid4())

        result = await service.run_ticket_text(input.text, session_id=input.session_id)
        answer = answer_payload_to_output(result.answer.response)
        return TicketOutput(
            triage=result.triage,
            response=answer.response,
            documents=answer.documents,
            auto_publish=answer.auto_publish,
            session_id=result.triage.session_id or "",
        )
    except AppError as e:
        logger.warning(f"Ticket request failed with application error type {type(e).__name__}.", exc_info=True)
        raise app_error_to_http(e) from e
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Ticket request failed with unexpected error.", exc_info=True)
        raise unexpected_error_to_http() from e
