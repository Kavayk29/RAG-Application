"""Phase 9: LangSmith tracing. Every question becomes one trace: a tree of its steps with timings.

Off unless LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set. When off, @traceable does nothing.

Privacy: a trace's inputs and outputs are the user's question and their PDF text, sent to LangSmith's
servers. So TRACE_TEXT is off by default: inputs and outputs are hidden, and each step keeps only metadata
(ids, counts, timings, chunk-check verdicts). The ids (message_id, chunk ids) find the real text in OUR database.
Turn TRACE_TEXT on only on your own machine, with your own PDFs.

The LangGraph nodes are traced by LangGraph itself; our functions inside and around them use @traceable,
so they nest under the same question.
"""

import asyncio
import logging
import os

from langsmith.run_helpers import get_current_run_tree

from app.config import get_settings

logger = logging.getLogger("app.tracing")


def setup() -> None:
    """Pass the settings to the LangSmith SDK, which reads them from the environment."""
    settings = get_settings()
    if not (settings.langsmith_tracing and settings.langsmith_api_key):
        os.environ["LANGSMITH_TRACING"] = "false"
        return
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    if settings.langsmith_workspace_id:
        os.environ["LANGSMITH_WORKSPACE_ID"] = settings.langsmith_workspace_id
    hide = "false" if settings.trace_text else "true"
    os.environ["LANGSMITH_HIDE_INPUTS"] = hide
    os.environ["LANGSMITH_HIDE_OUTPUTS"] = hide
    logger.info("tracing on", extra={"project": settings.langsmith_project, "text": settings.trace_text})


def note(**fields) -> None:
    """Add ids and numbers to the current step of the trace. Kept even when text is hidden."""
    run = get_current_run_tree()
    if run is not None:
        run.add_metadata(fields)


def usage(model: str, input_tokens: int, output_tokens: int, provider: str = "google") -> None:
    """Record a Gemini call's token counts on the current step. Stored as metadata, so they show even when
    the text is hidden; LangSmith adds them up per trace (and prices them when it knows the model)."""
    run = get_current_run_tree()
    if run is None:
        return
    run.add_metadata({"ls_provider": provider, "ls_model_name": model})
    run.set(usage_metadata={"input_tokens": input_tokens, "output_tokens": output_tokens,
                            "total_tokens": input_tokens + output_tokens})


def current_run_id() -> str | None:
    """The id of the current step's trace, to attach feedback to it later. None when tracing is off."""
    run = get_current_run_tree()
    return str(run.id) if run is not None else None


async def feedback(run_id: str | None, key: str, score: float, comment: str | None = None) -> None:
    """Attach a score to a finished trace (shown in LangSmith next to it). Does nothing when tracing is off."""
    if run_id is None or os.environ.get("LANGSMITH_TRACING") != "true":
        return
    from langsmith import Client

    try:
        # The SDK call is blocking HTTP: run it in a thread so the worker keeps answering.
        await asyncio.to_thread(Client().create_feedback, run_id, key, score=score, comment=comment)
    except Exception as error:
        logger.warning("could not send feedback to LangSmith", extra={"error": repr(error)[:200]})
