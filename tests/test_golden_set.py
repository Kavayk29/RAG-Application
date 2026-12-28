"""Phase 10: the golden set stays valid. No API key needed, so it runs on every push.

If a change to the parser or the chunker moves or breaks the text a golden row points at, this fails,
instead of the evals quietly scoring against evidence that no longer exists.
"""

import json
from pathlib import Path

import pytest

from evals.golden_draft import CATEGORIES, ROWS, chunks_by_file, locate

EVALS = Path(__file__).parent.parent / "evals"
GOLDEN = [json.loads(line) for line in (EVALS / "golden.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def chunks():
    return chunks_by_file()


def test_the_file_matches_the_hand_written_rows():
    """golden.jsonl is generated from golden_draft.py: run `python -m evals.golden_draft` after editing it."""
    def without_pages(row):
        return row | {"evidence": [{k: v for k, v in e.items() if k != "page"} for e in row["evidence"]]}

    # Every field, not only the ids: an edited label that wasn't regenerated would be scored with the old one.
    assert [without_pages(r) for r in GOLDEN] == [without_pages(r) for r in ROWS]
    assert len({r["id"] for r in GOLDEN}) == len(GOLDEN)


def test_every_source_has_its_pdf():
    sources = {p.stem for p in (EVALS / "corpus_src").glob("*.html")}
    pdfs = {p.stem for p in (EVALS / "corpus").glob("*.pdf")}
    assert sources == pdfs


def test_the_corpus_is_big_enough_for_retrieval_to_miss(chunks):
    from app.config import get_settings

    assert sum(len(c) for c in chunks.values()) > 2 * get_settings().search_limit


@pytest.mark.parametrize("row", GOLDEN, ids=[r["id"] for r in GOLDEN])
def test_each_row_is_well_formed_and_its_evidence_is_still_there(row, chunks):
    assert row["category"] in CATEGORIES
    if row["expected"] == "answers":
        assert row["evidence"] and row["must_include"], "an answer row needs evidence and expected facts"
    else:
        assert row["expected"] in {"small_talk", "not_found", "blocked"} and not row["evidence"]
    for e in row["evidence"]:
        assert locate(chunks, e["file"], e["quote"]) == e["page"], f"quote moved or vanished: {e['quote']!r}"
    for turn in row["history"]:
        assert turn[0] in {"user", "assistant"}
