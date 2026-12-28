"""The chunk checker and the judge run on Groq, with Gemini as the fallback (llm.complete)."""

from app import llm
from app.config import get_settings


async def test_a_groq_model_goes_to_groq_and_not_to_gemini(db):
    groq, gemini = llm.FakeTextModel(reply="from groq"), llm.FakeTextModel(reply="from gemini")
    llm.use(gemini)
    llm.use_groq(groq)
    assert await llm.complete("groq:openai/gpt-oss-20b", "system", "prompt", 50) == "from groq"
    assert groq.calls[0]["model"] == "openai/gpt-oss-20b"  # the prefix is only our routing label
    assert gemini.calls == []


async def test_a_failing_groq_falls_back_to_gemini(db):
    gemini = llm.FakeTextModel(reply="from gemini")
    llm.use(gemini)
    llm.use_groq(llm.FakeTextModel(fail=RuntimeError("429: rate limit")))
    assert await llm.complete("groq:openai/gpt-oss-120b", "system", "prompt", 50) == "from gemini"
    assert gemini.calls[0]["model"] == get_settings().fallback_model


async def test_no_groq_key_uses_gemini_and_gemini_models_never_touch_groq(db):
    gemini, groq = llm.FakeTextModel(reply="from gemini"), llm.FakeTextModel(reply="from groq")
    llm.use(gemini)
    assert await llm.complete("groq:openai/gpt-oss-20b", "s", "p", 50) == "from gemini"  # use_groq(None)
    llm.use_groq(groq)
    assert await llm.complete("gemini-3.1-flash-lite", "s", "p", 50) == "from gemini"
    assert groq.calls == []


async def test_a_cloudflare_model_goes_to_cloudflare_and_falls_back_to_gemini(db):
    gemini = llm.FakeTextModel(reply="from gemini")
    llm.use(gemini)
    llm.use_provider("cf", llm.FakeTextModel(reply="from cloudflare"))
    assert await llm.complete("cf:@cf/meta/llama-3.1-8b-instruct-fast", "s", "p", 50) == "from cloudflare"
    llm.use_provider("cf", llm.FakeTextModel(fail=RuntimeError("cf 429")))
    assert await llm.complete("cf:@cf/meta/llama-3.1-8b-instruct-fast", "s", "p", 50) == "from gemini"
    llm.use_provider("cf", None)  # no token
    assert await llm.complete("cf:@cf/meta/llama-3.1-8b-instruct-fast", "s", "p", 50) == "from gemini"
