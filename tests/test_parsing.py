"""Phase 3: parsing PDFs into clean Markdown pages (app/parsing.py), and what the worker does with the result."""

import pymupdf
import pytest

from app import parsing, worker
from tests.test_worker import status_of, upload


def image_page(pdf: pymupdf.Document) -> None:
    """A page that is only a picture, like a scanned sheet of paper."""
    page = pdf.new_page()
    picture = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), False)
    picture.clear_with(220)
    page.insert_image(page.rect, pixmap=picture)


def grid_table(page: pymupdf.Page, rows: list[list[str]], top: float) -> None:
    """Draw a table with lines around every cell, the way most real PDF tables look."""
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            rect = pymupdf.Rect(72 + c * 120, top + r * 24, 192 + c * 120, top + (r + 1) * 24)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 6, rect.y1 - 8), cell, fontsize=11)


def report(pages: int = 4) -> pymupdf.Document:
    """A small report: the same header and footer on every page, a heading and a sentence on each."""
    pdf = pymupdf.open()
    for number in range(1, pages + 1):
        page = pdf.new_page()
        page.insert_text((72, 40), "ACME CORP - CONFIDENTIAL", fontsize=8)
        page.insert_htmlbox(
            pymupdf.Rect(72, 80, 540, 400),
            f"<h2>Section {number}</h2><p>This section explains part {number} of the plan in a few plain words.</p>",
        )
        page.insert_text((280, 780), f"Page {number} of {pages}", fontsize=8)
    return pdf


# ---------- clean_text ----------

@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("pro\ufb01t", "profit"),  # the "fi" ligature
        ("in\u00adformation and zero\u200bwidth", "information and zerowidth"),  # soft hyphen, zero-width space
        ("infor-\nmation", "information"),  # a word split across two lines
        ("## **Refunds**", "## Refunds"),  # a heading is already bold
        ("one\n\n\n\n\ntwo   ", "one\n\ntwo"),
    ],
)
def test_clean_text(raw, clean):
    assert parsing.clean_text(raw) == clean


def test_clean_text_keeps_real_hyphens():
    assert parsing.clean_text("A well-known e-mail\nAnd-Then") == "A well-known e-mail\nAnd-Then"


# ---------- headers and footers ----------

def test_repeated_header_and_page_numbers_are_removed_but_unique_lines_stay():
    pages = [f"ACME CONFIDENTIAL\n## Part {n}\nText of part {n}.\nPage {n} of 4" for n in range(1, 5)]
    cleaned, removed = parsing.remove_headers_and_footers(pages)
    assert cleaned[0] == "## Part 1\nText of part 1."
    assert "ACME CONFIDENTIAL" in removed and "Page 4 of 4" in removed


def test_a_line_on_only_two_pages_is_never_treated_as_a_header():
    pages = ["Same line\nBody one", "Same line\nBody two", "Other\nBody three", "Other 2\nBody four"]
    cleaned, removed = parsing.remove_headers_and_footers(pages)
    assert cleaned[0].startswith("Same line") and removed == []


def test_a_repeated_line_in_the_middle_of_a_page_is_kept():
    middle = "\n".join(["Intro", "a", "b", "c", "See the appendix.", "d", "e", "f", "End"])
    cleaned, _ = parsing.remove_headers_and_footers([middle] * 4)
    assert "See the appendix." in cleaned[0]


def test_long_repeated_lines_are_kept():
    long_line = "This is a long sentence that repeats on every page but is far too long to be a header. " * 2
    cleaned, _ = parsing.remove_headers_and_footers([f"{long_line}\nBody {n}" for n in range(4)])
    assert long_line.strip() in cleaned[0]


# ---------- parse_pdf: a whole PDF ----------

def test_a_report_becomes_clean_markdown_pages():
    parsed = parsing.parse_pdf(report(pages=4))
    assert [page.number for page in parsed.pages] == [1, 2, 3, 4]
    first = parsed.pages[0].markdown
    assert first.startswith("# Section 1")  # heading kept, as Markdown (the biggest font on the page is level 1)
    assert "part 1 of the plan" in first
    assert "CONFIDENTIAL" not in first and "Page 1 of 4" not in first  # header and footer gone
    assert parsed.scanned_pages == []


def test_a_table_with_lines_becomes_a_markdown_table():
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 60), "Pricing", fontsize=16)
    grid_table(page, [["Plan", "Price", "Users"], ["Basic", "$10", "1"], ["Pro", "$25", "5"]], top=80)
    markdown = parsing.parse_pdf(pdf).pages[0].markdown
    assert "|Plan|Price|Users|" in markdown.replace(" ", "")
    assert "|Pro|$25|5|" in markdown.replace(" ", "")


def test_an_image_only_page_is_flagged_as_scanned():
    pdf = report(pages=3)
    image_page(pdf)
    parsed = parsing.parse_pdf(pdf)
    assert parsed.scanned_pages == [4]
    assert parsed.pages[0].scanned is False


def test_parser_version_names_the_library_version():
    assert parsing.PARSER_VERSION.startswith("pymupdf4llm-")


# ---------- the worker uses the parser ----------

async def test_worker_saves_scanned_pages_and_parser_version(user, db):
    pdf = report(pages=3)
    image_page(pdf)
    document_id = await upload(user, pdf.tobytes())
    await worker.process_next()
    row = await db.fetchrow("SELECT status, pages, scanned_pages, parser_version FROM documents WHERE id = $1", document_id)
    assert (row["status"], row["pages"], row["scanned_pages"]) == ("ready", 4, [4])
    assert row["parser_version"] == parsing.PARSER_VERSION


async def test_a_pdf_that_is_only_scans_fails_with_a_clear_reason(user, db):
    pdf = pymupdf.open()
    image_page(pdf)
    image_page(pdf)
    document_id = await upload(user, pdf.tobytes())
    await worker.process_next()
    row = await status_of(db, document_id)
    assert row["status"] == "failed" and "scan" in row["error"]


async def test_a_pdf_with_no_text_at_all_fails(user, db):
    pdf = pymupdf.open()
    pdf.new_page()
    document_id = await upload(user, pdf.tobytes())
    await worker.process_next()
    row = await status_of(db, document_id)
    assert (row["status"], row["error"]) == ("failed", "This PDF has no text in it.")


async def test_the_documents_list_shows_scanned_pages(user, db):
    from tests.conftest import client_with, log_in

    pdf = report(pages=3)
    image_page(pdf)
    await upload(user, pdf.tobytes())
    await worker.process_next()
    async with client_with(await log_in(user)) as client:
        [document] = (await client.get("/documents")).json()
    assert document["scanned_pages"] == [4]


def test_body_lines_that_differ_only_in_a_number_are_kept():
    pages = [f"This is the text of page {n}." for n in range(1, 5)]
    cleaned, removed = parsing.remove_headers_and_footers(pages)
    assert cleaned == pages and removed == []


def test_numbered_headings_are_never_removed():
    pages = [f"## Section {n}\nBody {n} with its own words." for n in range(1, 5)]
    cleaned, _ = parsing.remove_headers_and_footers(pages)
    assert cleaned[2].startswith("## Section 3")


def test_a_page_is_never_emptied_by_header_removal():
    pages = [f"Slide {n}" for n in range(1, 5)]
    cleaned, removed = parsing.remove_headers_and_footers(pages)
    assert cleaned == pages and removed == []


def test_headings_with_ligatures_are_kept():
    """PyMuPDF4LLM empties headings like "Office" ("ffi" is one glyph); we read them again from the page."""
    pdf = pymupdf.open()
    for word in ("Office hours", "Profit", "Refunds"):
        pdf.new_page().insert_htmlbox(pymupdf.Rect(72, 72, 540, 700), f"<h2>{word}</h2><p>Body text for {word}.</p>")
    pages = parsing.parse_pdf(pdf).pages
    first_lines = [page.markdown.splitlines()[0] for page in pages]
    assert [line.lstrip("#").strip() for line in first_lines] == ["Office hours", "Profit", "Refunds"]
    assert all(line.startswith("#") for line in first_lines)
