"""Gemini text models: the part of Gemini that writes text (embeddings.py is the part that makes vectors).

Two uses: rewriting a follow-up question (complete: short, all at once), and writing the answer
(stream_answer: the words arrive in pieces as Gemini writes them, so the page can show them at once).

Tests and CI have no Gemini key, so they use FakeTextModel, which returns what a test tells it to and
records every call. Same idea as FakeEmbedder and the in-memory file store.
"""

import asyncio
import logging
import random
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Protocol

from google import genai
from google.genai import errors, types
from langsmith import traceable

from app.config import get_settings

settings = get_settings()
logger = logging.getLogger("app.llm")

TEMPORARY_STATUS_CODES = {429, 500, 502, 503, 504}  # busy or briefly broken: worth trying again
Turns = list[tuple[str, str]]  # (role, text), roles "user" and "model"


class LLMError(Exception):
    """Gemini couldn't give an answer. `message` is safe to show the user."""

    message = "Gemini isn't answering right now. Please try again in a minute."


class EmptyAnswerError(LLMError):
    message = "Gemini returned an empty answer. Please try asking in other words."


def is_temporary(error: Exception) -> bool:
    if isinstance(error, errors.APIError):
        return error.code in TEMPORARY_STATUS_CODES
    return isinstance(error, (TimeoutError, OSError)) or type(error).__module__.startswith("httpx")


class TextModel(Protocol):
    async def complete(self, model: str, system: str, prompt: str, max_output_tokens: int, json: bool = False) -> str:
        """One short reply, all at once (no streaming). json=True: the reply is a JSON object."""
        ...

    def stream(self, model: str, system: str, turns: Turns) -> AsyncIterator[str]:
        """The reply in pieces, as they are written."""
        ...


class GeminiTextModel:
    def __init__(self, api_key: str, timeout_seconds: float):
        # The timeout is per request, in milliseconds. A slow call fails instead of hanging the request.
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000))
        )
        # Answers are longer, so they get their own client and timeout (no browser waits on the worker).
        self._answer_client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(settings.answer_timeout_seconds * 1000))
        )

    async def stream(self, model: str, system: str, turns: Turns) -> AsyncIterator[str]:
        chunks = await self._answer_client.aio.models.generate_content_stream(
            model=model,
            contents=[types.Content(role=role, parts=[types.Part(text=text)]) for role, text in turns],
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=settings.answer_max_tokens,
                thinking_config=types.ThinkingConfig(thinking_level=settings.answer_thinking_level),
            ),
        )
        async for chunk in chunks:
            if chunk.text:
                yield chunk.text

    async def complete(self, model: str, system: str, prompt: str, max_output_tokens: int, json: bool = False) -> str:
        response = await self._client.aio.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0,  # the same input gives (nearly) the same output: right for rewriting
                max_output_tokens=max_output_tokens,
                response_mime_type="application/json" if json else None,  # Gemini then replies with valid JSON
                # Short, simple tasks: thinking adds seconds and cost for no gain.
                thinking_config=types.ThinkingConfig(thinking_level=settings.helper_thinking_level),
            ),
        )
        return response.text or ""


@dataclass
class FakeTextModel:
    """For tests. `reply` is the rewrite, or a function of the prompt; `answer` is the streamed answer, or a
    function of the turns. `fail` makes every call raise; `break_after` makes a stream break after n pieces."""

    reply: str | Callable[[str], str] = ""
    answer: str | Callable[[Turns], str] = "An answer [1]."
    fail: Exception | None = None
    break_after: int | None = None
    calls: list[dict] = field(default_factory=list)

    async def complete(self, model: str, system: str, prompt: str, max_output_tokens: int, json: bool = False) -> str:
        self.calls.append({"model": model, "system": system, "prompt": prompt})
        if self.fail is not None:
            raise self.fail
        return self.reply(prompt) if callable(self.reply) else self.reply

    async def stream(self, model: str, system: str, turns: Turns) -> AsyncIterator[str]:
        self.calls.append({"model": model, "system": system, "turns": turns})
        if self.fail is not None:
            raise self.fail
        text = self.answer(turns) if callable(self.answer) else self.answer
        for i, word in enumerate(text.split(" ")):
            if self.break_after is not None and i >= self.break_after:
                raise ConnectionResetError("stream broke")
            yield word if i == 0 else " " + word


_model: TextModel | None = None
# One limiter per model name, because the free tier counts calls per model. In this process only:
# several processes would need a shared limiter in Redis (same note as embeddings).
_limiters: dict[str, "RateLimiter"] = {}


async def _wait_for_quota(model: str) -> None:
    from app.embeddings import RateLimiter  # the same sliding-window limiter the embeddings use

    if model not in _limiters:
        _limiters[model] = RateLimiter(settings.text_calls_per_minute)
    await _limiters[model].acquire(1)


def connect() -> None:
    """Pick the text model at start-up: Gemini when a key is set."""
    global _model
    if settings.gemini_api_key:
        _model = GeminiTextModel(settings.gemini_api_key, settings.helper_timeout_seconds)
        logger.info("text model ready", extra={"model": settings.chat_model})
    else:
        _model = None
        logger.warning("GEMINI_API_KEY is not set: questions can't be answered")


def use(model: TextModel | None) -> None:
    """Swap the text model (tests use FakeTextModel)."""
    global _model
    _model = model


def enabled() -> bool:
    return _model is not None


async def complete(model: str, system: str, prompt: str, max_output_tokens: int, json: bool = False) -> str:
    if _model is None:
        raise RuntimeError("no text model configured")
    if isinstance(_model, GeminiTextModel):
        await _wait_for_quota(model)
    return await _model.complete(model, system, prompt, max_output_tokens, json=json)


@traceable(name="answer", run_type="llm")
async def stream_answer(system: str, turns: Turns) -> AsyncIterator[str]:
    """The answer in pieces. Raises LLMError if Gemini can't answer.

    Until the first piece arrives, busy or briefly broken calls are retried here, with growing waits plus a
    random part (exponential backoff with jitter). Once words have been sent to the page, a broken stream is
    not retried here: the worker puts the question back and the page is told to start the answer again.
    """
    if _model is None:
        raise RuntimeError("no text model configured")
    attempts = settings.answer_open_retries + 1
    for attempt in range(1, attempts + 1):
        if isinstance(_model, GeminiTextModel):
            await _wait_for_quota(settings.chat_model)
        pieces = _model.stream(settings.chat_model, system, turns)
        try:
            first = await asyncio.wait_for(anext(pieces, None), settings.answer_timeout_seconds)
            break
        except Exception as error:
            if not is_temporary(error):
                logger.warning("gemini refused the answer call", extra={"error": repr(error)[:300]})
                raise LLMError() from error
            logger.warning("gemini attempt failed", extra={"attempt": attempt, "error": repr(error)[:300]})
            if attempt == attempts:
                raise LLMError() from error
        await asyncio.sleep(settings.answer_retry_base_seconds * 2 ** (attempt - 1) * random.uniform(0.75, 1.25))
    if not first:  # for example, blocked by Gemini's safety filter
        raise EmptyAnswerError()
    yield first
    while True:
        try:
            piece = await asyncio.wait_for(anext(pieces, None), settings.answer_timeout_seconds)
        except Exception as error:
            raise LLMError() from error
        if piece is None:
            return
        yield piece
