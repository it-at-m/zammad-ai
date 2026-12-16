"""Answer formatting chain: reformat the drafted answer through the configured format prompt."""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langfuse import propagate_attributes

from app.models.answer import AnswerCandidate


async def format_answer(
    chat_model: BaseChatModel,
    structured_response: AnswerCandidate,
    langfuse_client: Any | None,
    format_prompt: str,
    format_langfuse_prompt: Any,
    session_id: str | None = None,
    tags: list[str] | None = None,
) -> AnswerCandidate:
    """Format the answer of the agent.

    Parameters:
        chat_model (BaseChatModel): Model that renders the final answer text.
        structured_response (AnswerCandidate): Draft answer whose response and subject are reformatted.
        langfuse_client (Any | None): Langfuse client used to build the run config; None to use a
            default config.
        format_prompt (str): System prompt text of the formatting chain.
        format_langfuse_prompt (Any): Langfuse prompt object attached to the prompt template;
            None to skip.
        session_id (str | None): Session id propagated to Langfuse. Defaults to None.
        tags (list[str] | None): Langfuse tags propagated to the formatting span.
    """
    prompt_template = ChatPromptTemplate(
        messages=[
            ("system", format_prompt),
            ("human", "{answer_payload}"),
        ]
    )
    if format_langfuse_prompt is not None:
        prompt_template.metadata = {"langfuse_prompt": format_langfuse_prompt}

    config: RunnableConfig = (
        langfuse_client.build_config(session_id=session_id, run_name="format_answer")
        if langfuse_client is not None
        else RunnableConfig()
    )
    structured_model = chat_model.with_structured_output(AnswerCandidate)
    chain = prompt_template | structured_model
    with propagate_attributes(session_id=session_id, tags=tags or []):
        result = await chain.ainvoke(
            {"answer_payload": structured_response.model_dump_json(indent=2)},
            config=config,
        )

    return result if isinstance(result, AnswerCandidate) else AnswerCandidate.model_validate(result)
