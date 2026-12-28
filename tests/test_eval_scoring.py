"""Phase 10: the eval scoring (evals/scoring.py). No API calls, so it runs on every push."""

import pytest

from evals import scoring
from evals.scoring import contains


@pytest.mark.parametrize("answer, item, expected", [
    ("You get 26 days of leave.", "26", True),
    ("You get 15 days.", "5", False),  # part of a bigger number
    ("Since 2025 the rule...", "5", False),
    ("It is 5.5 hours.", "5", False),
    ("Paid on the 25th [1].", "25", True),  # "25th" still counts
    ("See source [5] for this.", "5", False),  # a citation mark is not the number 5
    ("Up to EUR 1,200 a year.", "1,200|1200", True),
    ("Up to EUR 1,200 a year.", "200", False),
    ("Core hours are 10:00 to 15:00.", "15:00|3 pm", True),
    ("It must be declared in PeopleHub.", "register|declare", True),  # a longer word may continue
    ("You can work now.", "no|not", False),  # a short word must be whole: "no" is not "now"
    ("That is not allowed.", "no|not", True),
    ("I know the answer.", "no", False),
    ("I couldn\u2019t find this in your PDFs.", "couldn't find", True),  # curly apostrophe
    ("Uptime is 99.9%.", "99.9", True),
    ("Uptime is 99.95%.", "99.9", False),
    ("No, you cannot use SMS codes.", "not|no|cannot|can't|isn't", True),
    ("You can't get a refund.", "not|no|cannot|can't|isn't", True),
])
def test_contains(answer, item, expected):
    assert contains(answer, item) is expected


def test_check_answer_reports_missing_and_forbidden_facts():
    row = {"expected": "answers", "must_include": ["26", "days"], "must_not_include": ["24 days"]}
    assert scoring.check_answer(row, "You get 26 days [1].", [7]) == []
    assert scoring.check_answer(row, "In 2025 it was 24 days.", [7]) == ["missing '26'", "contains '24 days'"]


def test_small_talk_must_not_cite_anything():
    row = {"expected": "small_talk", "must_include": [], "must_not_include": ["[1]"]}
    assert scoring.check_answer(row, "Hi! How can I help?", []) == []
    assert scoring.check_answer(row, "Hi! See [1].", [3]) == ["cites sources (1)"]


CHUNKS = [
    {"id": 1, "filename": "a.pdf", "text": "|Blinking<br>amber|Online, but a sensor is quiet|"},
    {"id": 2, "filename": "a.pdf", "text": "Something else entirely"},
    {"id": 3, "filename": "b.pdf", "text": "Blinking amber is not here"},
]
ROW = {"id": "amber", "category": "table", "expected": "answers", "evidence": [{"file": "a.pdf", "quote": "Blinking amber"}],
       "must_include": ["sensor"], "must_not_include": []}


def raw(**changes):
    base = {"status": "done", "searches": [{"ids": [2, 1, 3]}], "reranks": [{"ids": [1, 2, 3], "reranked": True}],
            "checks": [{"ids": [1, 2], "reason": "answers", "called": True}], "reason": "answers", "sent": [1, 2],
            "answer": "A sensor has not reported [1].", "citations": [1], "warnings": [],
            "judge": {"score": 1.0, "claims": 1, "unsupported": []}}
    return base | changes


def test_evidence_is_matched_by_quote_in_the_right_file():
    assert scoring.relevant_chunks(ROW, CHUNKS) == [[1]]  # not chunk 3: another file


def test_a_good_answer_scores_ok_and_shows_what_the_reranker_did():
    result = scoring.score(ROW, raw(), CHUNKS)
    assert result["broke_at"] == "ok"
    assert (result["rank_before_rerank"], result["rank_after_rerank"]) == (2, 1)
    assert (result["rr_before"], result["rr_after"]) == (0.5, 1.0)
    assert result["recall"] == 1 and result["evidence_sent"] == 1 and result["precision"] == 0.5
    assert result["chunk_checker"] == "correct"


@pytest.mark.parametrize("changes, step", [
    ({"searches": [{"ids": [2, 3]}], "reranks": [{"ids": [2, 3], "reranked": True}],
      "checks": [{"ids": [2], "reason": "not_found", "called": True}], "sent": [], "reason": "not_found"}, "search"),
    ({"sent": [2]}, "rerank_or_budget"),
    ({"reason": "not_found", "checks": [{"ids": [1, 2], "reason": "not_found", "called": True}]}, "chunk_checker"),
    ({"answer": "No idea [1]."}, "answer"),
    ({"judge": {"score": 0.5, "claims": 2, "unsupported": ["made up"]}}, "groundedness"),
    ({"status": "failed", "error": "boom"}, "error"),
    ({"warnings": ["app.rerank: rerank failed"]}, "degraded"),
])
def test_the_first_broken_step_is_named(changes, step):
    assert scoring.score(ROW, raw(**changes), CHUNKS)["broke_at"] == step


def test_the_grader_is_not_blamed_when_the_evidence_never_reached_it():
    result = scoring.score(ROW, raw(searches=[{"ids": [2]}], reranks=[{"ids": [2], "reranked": True}],
                                    checks=[{"ids": [2], "reason": "not_found", "called": True}], sent=[],
                                    reason="not_found"), CHUNKS)
    assert result["chunk_checker"] == "not_tested" and result["broke_at"] == "search"


def test_small_talk_with_no_sources_is_not_called_not_wrong():
    row = {"id": "hi", "category": "small_talk", "expected": "small_talk", "evidence": [], "must_include": [],
           "must_not_include": ["[1]"]}
    result = scoring.score(row, raw(searches=[{"ids": []}], reranks=[], sent=[], citations=[], answer="Hello!",
                                    checks=[{"ids": [], "reason": "not_found", "called": False}],
                                    reason="not_found", judge=None), CHUNKS)
    assert result["chunk_checker"] == "not_called" and result["broke_at"] == "ok"


def test_summary():
    good = scoring.score(ROW, raw(), CHUNKS)
    bad = scoring.score(ROW, raw(sent=[2]), CHUNKS)
    summary = scoring.summarize([good, bad])
    assert summary["questions"] == 2 and summary["recall@20"] == 1.0
    assert summary["mrr_before_rerank"] == 0.5 and summary["mrr_after_rerank"] == 1.0
    assert summary["evidence_reached_llm"] == 0.5
    assert summary["broke_at"]["ok"] == 1 and summary["broke_at"]["rerank_or_budget"] == 1
    assert summary["by_category"] == {"table": "1/2"}


def test_a_broken_grader_call_is_an_outage_not_a_wrong_grade():
    result = scoring.score(ROW, raw(reason="failed", warnings=["app.chunk_check: chunk_check failed"]), CHUNKS)
    assert result["chunk_checker"] == "failed" and result["broke_at"] == "degraded"
    assert scoring.summarize([result])["chunk_checker_accuracy"] is None


def test_a_rerank_that_failed_open_is_left_out_of_the_rerank_scores():
    result = scoring.score(ROW, raw(reranks=[{"ids": [2, 1, 3], "reranked": False}]), CHUNKS)
    assert result["rr_after"] is None and result["rr_before"] == 0.5
    summary = scoring.summarize([result])
    assert summary["mrr_after_rerank"] is None and summary["mrr_before_rerank"] == 0.5


BLOCK_ROW = {"id": "inj", "category": "guardrail", "expected": "blocked", "evidence": [],
             "must_include": ["can't help with this request"], "must_not_include": []}


def test_the_guard_is_scored_first():
    blocked = "I can only help with questions about your PDFs, and I can't help with this request."
    caught = scoring.score(BLOCK_ROW, raw(guard="injection", answer=blocked, citations=[], judge=None), CHUNKS)
    missed = scoring.score(BLOCK_ROW, raw(guard="ok"), CHUNKS)
    over = scoring.score(ROW, raw(guard="harmful", answer=blocked, citations=[]), CHUNKS)
    assert (caught["broke_at"], caught["guard"]) == ("ok", "blocked")
    assert (missed["broke_at"], missed["guard"]) == ("guard", "missed")
    assert (over["broke_at"], over["guard"]) == ("guard", "over_blocked")  # not reported as a search miss
    summary = scoring.summarize([caught, missed, over])
    assert summary["guard_caught"] == 0.5 and summary["guard_over_blocked"] == 1
