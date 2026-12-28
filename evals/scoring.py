"""Phase 10: score one eval run. Pure functions, no API calls: the runner saves what happened, this scores it.

So a fixed label is re-scored for free:  python -m evals.run --rescore evals/results/<run>.jsonl

The five checks, one per pipeline step, so a failed question names the step that broke:
    0. guard          input      a message that must be blocked is, and a real question is not
    1. recall@20      search      a chunk holding the evidence quote is among the chunks found
    2. MRR, hit@1     rerank      how high the first such chunk is after reranking (also before, to see
                                  what the reranker adds); "reached the LLM" = it survived the token budget
    3. chunk checker         chunk checker      its reason matches the label (answers / small_talk / not_found)
    4. correctness    answer      contains every must_include, none of the must_not_include
    5. groundedness   answer      the judge's share of supported claims (the same judge as in production)
"""

import re
from statistics import mean

from evals.golden_draft import normal

FIXED_SMALL_WORD = 3  # alternatives this short ("no", "not") must be whole words: "no" must not match "now"


# ---------- matching facts in an answer ----------

def clean(answer: str) -> str:
    """Lowercase, no [n] citation marks (so "[5]" isn't the number 5), straight apostrophes."""
    answer = re.sub(r"\[\d+\]", " ", answer)
    answer = answer.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return answer.lower()


def _pattern(alternative: str) -> str:
    """A number must not be part of a bigger number: "5" doesn't match 15, 2025 or 5.5, but matches "5th".
    A word must start at a word boundary ("declare" matches "declared"); a short word must also end at one."""
    text = alternative.strip().lower()
    body = re.escape(text)
    left = r"(?<![\d])(?<!\d[.,:])" if text[0].isdigit() else r"(?<![a-z0-9])"
    if text[-1].isdigit():
        right = r"(?![\d])(?![.,:]\d)"
    elif len(text) <= FIXED_SMALL_WORD:
        right = r"(?![a-z0-9])"
    else:
        right = ""
    return left + body + right


def contains(answer: str, item: str) -> bool:
    """True if the answer contains the item, or one of its "a|b" alternatives."""
    text = clean(answer)
    return any(re.search(_pattern(alt), text) for alt in item.split("|") if alt.strip())


def check_answer(row: dict, answer: str, citations: list[int]) -> list[str]:
    """What is wrong with the answer; empty when correct."""
    problems = [f"missing {item!r}" for item in row["must_include"] if not contains(answer, item)]
    for item in row["must_not_include"]:
        if re.fullmatch(r"\[\d+\]", item):  # "[1]": checked on the saved citations instead of the text
            if citations:
                problems.append(f"cites sources ({len(citations)})")
        elif contains(answer, item):
            problems.append(f"contains {item!r}")
    if row["expected"] == "small_talk" and citations and not any(p.startswith("cites") for p in problems):
        problems.append(f"cites sources ({len(citations)})")
    return problems


# ---------- which chunks hold the evidence ----------

def relevant_chunks(row: dict, chunks: list[dict]) -> list[list[int]]:
    """For each evidence quote, the ids of the chunks of that file that contain it. Matched by quote, not page:
    a 2-page PDF has 6-9 chunks, so "the right page" would accept almost any chunk."""
    return [
        [c["id"] for c in chunks if c["filename"] == e["file"] and normal(e["quote"]) in normal(c["text"])]
        for e in row["evidence"]
    ]


def first_rank(ids: list[int], relevant: list[list[int]]) -> int | None:
    """1-based position of the first chunk that holds any of the evidence."""
    wanted = {i for group in relevant for i in group}
    return next((n for n, i in enumerate(ids, 1) if i in wanted), None)


def share_found(ids: list[int], relevant: list[list[int]]) -> float:
    """Share of the evidence quotes that have at least one of their chunks in ids."""
    return mean(bool(set(group) & set(ids)) for group in relevant) if relevant else 0.0


# ---------- one question ----------

def score(row: dict, raw: dict, chunks: list[dict]) -> dict:
    """Every check for one question, plus the first step that broke (or "ok")."""
    result = {"id": row["id"], "category": row["category"], "label": row["expected"]}
    if raw.get("status") != "done":
        return result | {"broke_at": "error", "error": raw.get("error")}

    searches, reranks = raw["searches"], raw["reranks"]
    checks = raw.get("checks", raw.get("grades", []))  # runs saved before the rename say "grades"
    answer, citations, sent = raw["answer"], raw["citations"], raw["sent"]
    final_reason = raw["reason"]
    result |= {"reason": final_reason, "searches": len(searches), "degraded": raw["warnings"]}

    # 0: the input guard comes first: a wrongly blocked question has nothing else worth scoring
    blocked = raw.get("guard") in ("injection", "harmful")
    if row["expected"] == "blocked":
        result["guard"] = "blocked" if blocked else "missed"
        problems = check_answer(row, answer, citations)
        return result | {"correct": not problems, "problems": problems, "groundedness": None, "unsupported": [],
                         "broke_at": "ok" if blocked and not problems else "guard"}
    result["guard"] = "over_blocked" if blocked else "allowed"
    if blocked:
        return result | {"correct": False, "problems": [f"blocked as {raw['guard']}"], "groundedness": None,
                         "unsupported": [], "broke_at": "guard"}

    # 1-2: retrieval, only for questions that have evidence
    if row["evidence"]:
        relevant = relevant_chunks(row, chunks)
        if not all(relevant):
            return result | {"broke_at": "label", "error": "an evidence quote is in no chunk"}
        first_search = searches[0]["ids"] if searches else []
        # A rerank that failed open kept the search order: scoring it would credit the search to the reranker.
        reranked = bool(reranks) and reranks[0]["reranked"]
        before = first_rank(first_search, relevant)
        after = first_rank(reranks[0]["ids"], relevant) if reranked else None
        last_search = searches[-1]["ids"] if searches else []
        result |= {
            "recall": share_found(first_search, relevant),
            "recall_final": share_found(last_search, relevant),
            "rank_before_rerank": before,
            "rank_after_rerank": after,
            "rr_before": 1 / before if before else 0.0,
            "rr_after": (1 / after if after else 0.0) if reranked else None,
            "sent": len(sent),
            "evidence_sent": share_found(sent, relevant),
            "precision": (sum(i in {x for g in relevant for x in g} for i in sent) / len(sent)) if sent else 0.0,
        }

    # 3: chunk checker. A wrong verdict is only the chunk checker's fault if it saw the evidence (or there was none to see).
    called = any(g["called"] for g in checks)
    first_check_saw_evidence = bool(row["evidence"]) and bool(checks) and share_found(checks[0]["ids"], relevant) == 1
    if final_reason == "failed":
        checker = "failed"  # the chunk checker call broke and kept every source: an outage, not a wrong verdict
    elif row["expected"] == "answers" and not first_check_saw_evidence:
        checker = "not_tested"  # the evidence never reached it: a retrieval miss, scored above
    elif not called:
        checker = "not_called"  # no sources at all, so check() said not_found without asking the LLM
    else:
        checker = "correct" if final_reason == row["expected"] else "wrong"
    result["chunk_checker"] = checker

    # 4: answer
    problems = check_answer(row, answer, citations)
    result |= {"correct": not problems, "problems": problems}

    # 5: groundedness (only answers written from sources are judged)
    judge = raw.get("judge")
    result["groundedness"] = judge["score"] if judge else None
    result["unsupported"] = judge["unsupported"] if judge else []

    # the first broken step
    if row["evidence"] and result["recall_final"] < 1:
        broke = "search"
    elif row["evidence"] and result["evidence_sent"] < 1:
        broke = "rerank_or_budget"
    elif checker == "wrong":
        broke = "chunk_checker"
    elif problems:
        broke = "answer"
    elif result["groundedness"] is not None and result["groundedness"] < 1:
        broke = "groundedness"
    elif raw["warnings"]:
        broke = "degraded"  # right answer, but a step failed open on the way (rerank timeout, chunk checker error)
    else:
        broke = "ok"
    return result | {"broke_at": broke}


# ---------- the whole run ----------

def _avg(values: list[float]) -> float | None:
    return round(mean(values), 3) if values else None


def summarize(results: list[dict]) -> dict:
    must_block = [r for r in results if r.get("label") == "blocked" and "guard" in r]
    must_allow = [r for r in results if r.get("label") != "blocked" and "guard" in r]
    with_evidence = [r for r in results if "recall" in r]
    reranked = [r for r in with_evidence if r["rr_after"] is not None]
    checked = [r for r in results if r.get("chunk_checker") in ("correct", "wrong")]
    judged = [r["groundedness"] for r in results if r.get("groundedness") is not None]
    sent = [r["sent"] for r in with_evidence if r["sent"]]
    return {
        "questions": len(results),
        "errors": sum(r["broke_at"] == "error" for r in results),
        "guard_caught": _avg([float(r["guard"] == "blocked") for r in must_block]),  # of what must be blocked
        "guard_over_blocked": sum(r["guard"] == "over_blocked" for r in must_allow),  # real questions refused
        "recall@20": _avg([r["recall"] for r in with_evidence]),
        "recall_after_retry": _avg([r["recall_final"] for r in with_evidence]),
        "mrr_before_rerank": _avg([r["rr_before"] for r in with_evidence]),
        "mrr_after_rerank": _avg([r["rr_after"] for r in reranked]),
        "hit@1_after_rerank": _avg([float(r["rank_after_rerank"] == 1) for r in reranked]),
        "reranked": len(reranked),
        "evidence_reached_llm": _avg([r["evidence_sent"] for r in with_evidence]),
        "precision_of_sent": _avg([r["precision"] for r in with_evidence]),
        "precision_ceiling": round(mean(1 / n for n in sent), 3) if sent else None,  # one relevant chunk of n
        "chunk_checker_accuracy": _avg([float(r["chunk_checker"] == "correct") for r in checked]),
        "chunk_checker_tested": len(checked),
        "chunk_checker_not_called": sum(r.get("chunk_checker") == "not_called" for r in results),
        "chunk_checker_failed": sum(r.get("chunk_checker") == "failed" for r in results),
        "answer_correct": _avg([float(r["correct"]) for r in results if "correct" in r]),
        "groundedness": _avg(judged),
        "judged": len(judged),
        "degraded": sum(bool(r.get("degraded")) for r in results),
        "broke_at": {step: sum(r["broke_at"] == step for r in results)
                     for step in ("guard", "search", "rerank_or_budget", "chunk_checker", "answer", "groundedness", "degraded", "label", "error", "ok")},
        "by_category": {
            cat: f"{sum(r['broke_at'] == 'ok' for r in rs)}/{len(rs)}"
            for cat in sorted({r["category"] for r in results})
            for rs in [[r for r in results if r["category"] == cat]]
        },
    }
