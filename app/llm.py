"""Text models: Gemini (answers, rewrites, summaries) and Groq (the chunk checker and the judge, with Gemini as the
fallback). embeddings.py is the part that makes vectors.

Two uses: rewriting a follow-up question (complete: short, all at once), and writing the answer
(stream_answer: the words arrive in pieces as Gemini writes them, so the page can show them at once).

Tests and CI have no Gemini key, so they use FakeTextModel, which returns what a test tells it to and
records every call. Same idea as FakeEmbedder and the in-memory file store.
"""

import asyncio
import time
import logging
import random
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Protocol

import httpx
from google import genai
from google.genai import errors, types
from langsmith import traceable

from app import tracing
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


class SafetyBlocked(Exception):
    """Gemini's safety filter stopped the answer (output moderation). Not an outage: never retried.
    The worker replaces whatever was streamed with a fixed reply."""


# Why Gemini stopped. These mean its safety filter blocked the text (SPII: sensitive personal information).
BLOCKED_FINISH = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}
HARMS = ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_SEXUALLY_EXPLICIT",
         "HARM_CATEGORY_DANGEROUS_CONTENT")


def safety(threshold: str) -> list[types.SafetySetting]:
    """Set explicitly, so a model's default can't change what is blocked."""
    return [types.SafetySetting(category=getattr(types.HarmCategory, h), threshold=getattr(types.HarmBlockThreshold, threshold))
            for h in HARMS]


def _check_blocked(chunk) -> None:
    feedback = getattr(chunk, "prompt_feedback", None)
    if feedback is not None and feedback.block_reason:
        raise SafetyBlocked(str(feedback.block_reason))
    for candidate in chunk.candidates or []:
        reason = candidate.finish_reason
        name = getattr(reason, "name", str(reason or ""))
        if name in BLOCKED_FINISH:
            raise SafetyBlocked(name)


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
                # Output moderation: the answer is what the user reads. ONLY_HIGH by default, because HR or
                # medical PDFs (a harassment policy) must not be blocked for naming the topic.
                safety_settings=safety(settings.answer_safety_threshold),
            ),
        )
        usage = None
        async for chunk in chunks:
            usage = chunk.usage_metadata or usage  # the counts come with the last pieces
            _check_blocked(chunk)
            if chunk.text:
                yield chunk.text
        _record_usage(model, usage)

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
                # Helpers (rewrite, chunk checker, guard, judge) read unsafe text on purpose and are never shown to the
                # user. A blocked guard call would return "" and let the message through, so nothing is blocked.
                safety_settings=safety("OFF"),
            ),
        )
        _record_usage(model, response.usage_metadata)
        return response.text or ""


def _record_usage(model: str, usage) -> None:
    """Gemini's token counts to the trace. Output includes thinking tokens: they are billed as output."""
    if usage is None:
        return
    output = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    tracing.usage(model, usage.prompt_token_count or 0, output)


@dataclass
class FakeTextModel:
    """For tests. `reply` is the rewrite, or a function of the prompt; `answer` is the streamed answer, or a
    function of the turns. `fail` makes every call raise; `break_after` makes a stream break after n pieces."""

    reply: str | Callable[[str], str] = ""
    answer: str | Callable[[Turns], str] = "An answer [1]."
    fail: Exception | None = None
    break_after: int | None = None
    block_after: int | None = None  # the safety filter stops the stream after n pieces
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
            if self.block_after is not None and i >= self.block_after:
                raise SafetyBlocked("SAFETY")
            yield word if i == 0 else " " + word


class ProviderError(Exception):
    pass


GroqError = ProviderError  # the old name


class OpenAICompatibleModel:
    """A chat completions API in the OpenAI format (Groq, Cloudflare Workers AI), for short JSON replies.
    No streaming needed: answers stay on Gemini."""

    def __init__(self, provider: str, url: str, api_key: str, timeout_seconds: float):
        self.provider, self.url = provider, url
        self._client = httpx.AsyncClient(headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_seconds)

    async def complete(self, model: str, system: str, prompt: str, max_output_tokens: int, json: bool = False) -> str:
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_output_tokens + settings.groq_reasoning_tokens,  # room for a reasoning model's thinking
        }
        if json:
            body["response_format"] = {"type": "json_object"}
        if "gpt-oss" in model:
            # Short tasks think little. The judge thinks more: on "low" it once marked a correct answer unsupported.
            judge = f"{self.provider}:{model}" == settings.judge_model
            body["reasoning_effort"] = settings.judge_reasoning_effort if judge else "low"
            if self.provider == "groq":
                body["include_reasoning"] = False
        response = await self._client.post(self.url, json=body)
        if response.status_code != 200:
            raise ProviderError(f"{self.provider} {response.status_code}: {response.text[:200]}")
        data = response.json()
        usage = data.get("usage") or {}
        tracing.usage(model, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), provider=self.provider)
        content = data["choices"][0]["message"].get("content")
        if not content:  # a reasoning model that used its whole budget thinking
            raise ProviderError(f"{self.provider}: empty reply")
        return content


def GroqTextModel(api_key: str, timeout_seconds: float) -> OpenAICompatibleModel:
    return OpenAICompatibleModel("groq", "https://api.groq.com/openai/v1/chat/completions", api_key, timeout_seconds)


def CloudflareTextModel(account_id: str, api_token: str, timeout_seconds: float) -> OpenAICompatibleModel:
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions"
    return OpenAICompatibleModel("cf", url, api_token, timeout_seconds)


_model: TextModel | None = None
# Other companies' models, by prefix: "groq:<model>" and "cf:<model>" (Cloudflare Workers AI). A missing key
# or any failure sends the call to Gemini's fallback_model instead, so the app never breaks.
_providers: dict[str, TextModel | None] = {"groq": None, "cf": None}
PER_MINUTE = {"groq": "groq_calls_per_minute", "cf": "cloudflare_calls_per_minute"}
# One limiter per model name, because the free tier counts calls per model. In this process only:
# several processes would need a shared limiter in Redis (same note as embeddings).
_limiters: dict[str, "RateLimiter"] = {}


async def _wait_for_quota(model: str, per_minute: int | None = None) -> None:
    from app.embeddings import RateLimiter  # the same sliding-window limiter the embeddings use

    if model not in _limiters:
        _limiters[model] = RateLimiter(per_minute or settings.text_calls_per_minute)
    await _limiters[model].acquire(1)


def connect() -> None:
    """Pick the text models at start-up: Gemini, and each other provider whose key is set."""
    global _model
    _providers["groq"] = (GroqTextModel(settings.groq_api_key, settings.groq_timeout_seconds)
                          if settings.groq_api_key else None)
    _providers["cf"] = (CloudflareTextModel(settings.cloudflare_account_id, settings.cloudflare_api_token,
                                            settings.groq_timeout_seconds)
                        if settings.cloudflare_account_id and settings.cloudflare_api_token else None)
    for name, model in _providers.items():
        if model is None:
            logger.warning("provider key not set: its models use the Gemini fallback", extra={"provider": name})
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


def use_provider(name: str, model: TextModel | None) -> None:
    """Swap another provider's model (tests use a FakeTextModel here too)."""
    _providers[name] = model


def use_groq(model: TextModel | None) -> None:
    use_provider("groq", model)


def provider_on(name: str) -> bool:
    return _providers.get(name) is not None


def enabled() -> bool:
    return _model is not None


async def complete(model: str, system: str, prompt: str, max_output_tokens: int, json: bool = False) -> str:
    """One short reply. "groq:<model>" or "cf:<model>" tries that provider first; if it fails in any way,
    Gemini's fallback_model answers."""
    prefix, _, name = model.partition(":")
    if name and prefix in _providers:
        provider = _providers[prefix]
        if provider is not None:
            started = time.perf_counter()
            try:
                if isinstance(provider, OpenAICompatibleModel):
                    await _wait_for_quota(model, getattr(settings, PER_MINUTE[prefix]))
                reply = await provider.complete(name, system, prompt, max_output_tokens, json=json)
                tracing.note(provider=prefix, model=name)
                return reply
            except Exception as error:
                logger.warning("provider failed, using the fallback", extra={
                    "provider": prefix, "model": name, "error": repr(error)[:200],
                    "duration_ms": round((time.perf_counter() - started) * 1000)})
        tracing.note(provider="google", model=settings.fallback_model, fallback=True, wanted=model)
        model = settings.fallback_model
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
        except SafetyBlocked:
            raise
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
        except SafetyBlocked:
            raise
        except Exception as error:
            raise LLMError() from error
        if piece is None:
            return
        yield piece
