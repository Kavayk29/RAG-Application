"""Phase 7: the LangGraph retrieval loop. A missed search is retried once with new wording; small talk never is."""

import json

import pytest

from app import llm, rag_graph
from app.config import get_settings
from tests.test_hybrid_search import ready


@pytest.fixture(autouse=True)
def no_floor(monkeypatch):
    """Fake embeddings are random-ish, so they'd fall under the 0.5 floor and the search would find nothing."""
    monkeypatch.setattr(get_settings(), "min_similarity", 0.0)


class Script:
    """A fake model for the helper calls: the chunk checker answers from a list, the retry rewrite with a fixed query."""

    def __init__(self, checks: list[dict], retry: str = "termination notice days"):
        self.checks, self.retry = list(checks), retry
        self.seen: list[str] = []

    def __call__(self, prompt: str) -> str:
        if "Message:" in prompt:  # the chunk checker
            self.seen.append("check")
            return json.dumps(self.checks.pop(0))
        if "Already searched" in prompt:  # the retry rewrite
            self.seen.append("reword")
            return self.retry
        return "unused"  # a follow-up rewrite (no history here, so never called)


async def run(user, script: Script):
    llm.use(llm.FakeTextModel(reply=script))
    return await rag_graph.run(user.id, "What is the notice period?", [])


async def test_a_hit_answers_after_one_search(user, db):
    await ready(user)
    script = Script([{"needed": True, "reason": "answers"}])
    state = await run(user, script)
    assert state["reason"] == "answers" and state["sources"] and len(state["queries"]) == 1
    assert script.seen == ["check"]


async def test_small_talk_is_never_retried(user, db):
    await ready(user)
    script = Script([{"needed": False, "reason": "small_talk"}])
    state = await run(user, script)
    assert state["sources"] == [] and state["reason"] == "small_talk" and script.seen == ["check"]


async def test_a_miss_is_searched_again_with_new_wording(user, db):
    await ready(user)
    script = Script([{"needed": False, "reason": "not_found"}, {"needed": True, "reason": "answers"}])
    state = await run(user, script)
    assert script.seen == ["check", "reword", "check"]
    assert state["queries"] == ["What is the notice period?", "termination notice days"]
    assert state["reason"] == "answers" and state["sources"]
    assert state["found"].question == "termination notice days"


async def test_the_retry_is_used_only_once(user, db):
    await ready(user)
    script = Script([{"needed": False, "reason": "not_found"}, {"needed": False, "reason": "not_found"}])
    state = await run(user, script)
    assert script.seen == ["check", "reword", "check"]  # no second reword
    assert state["sources"] == [] and state["reason"] == "not_found" and len(state["queries"]) == 2


async def test_no_new_wording_stops_the_loop(user, db):
    await ready(user)
    script = Script([{"needed": False, "reason": "not_found"}], retry="What is the notice period?")  # same as tried
    state = await run(user, script)
    assert script.seen == ["check", "reword"] and len(state["queries"]) == 1 and state["sources"] == []


async def test_without_pdfs_nothing_is_graded(user, db):
    script = Script([])
    state = await run(user, script)
    assert state["reason"] == "no_documents" and script.seen == []


def test_tracing_stays_off_without_a_key(monkeypatch):
    import os
    from app import tracing
    monkeypatch.setattr(get_settings(), "langsmith_tracing", True)
    monkeypatch.setattr(get_settings(), "langsmith_api_key", "")
    tracing.setup()
    assert os.environ["LANGSMITH_TRACING"] == "false"


def test_tracing_hides_text_unless_asked(monkeypatch):
    import os
    from app import tracing
    s = get_settings()
    monkeypatch.setattr(s, "langsmith_tracing", True)
    monkeypatch.setattr(s, "langsmith_api_key", "test-key")
    for name in ["LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_HIDE_INPUTS", "LANGSMITH_HIDE_OUTPUTS"]:
        monkeypatch.delenv(name, raising=False)
    tracing.setup()
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true" and os.environ["LANGSMITH_HIDE_OUTPUTS"] == "true"
    monkeypatch.setattr(s, "trace_text", True)
    tracing.setup()
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "false"
    monkeypatch.setenv("LANGSMITH_TRACING", "false")  # leave tracing off for the other tests


def test_gemini_token_counts_go_to_the_trace_with_thinking_as_output(monkeypatch):
    from types import SimpleNamespace

    from app import llm, tracing

    seen = []
    monkeypatch.setattr(tracing, "usage", lambda *args: seen.append(args))
    llm._record_usage("m", SimpleNamespace(prompt_token_count=100, candidates_token_count=20, thoughts_token_count=5))
    llm._record_usage("m", None)  # no counts: nothing recorded
    assert seen == [("m", 100, 25)]
