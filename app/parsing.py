"""Parsing: turn a PDF into clean Markdown, one page at a time.

PyMuPDF4LLM (layout mode) does the hard part: reading order, headings from font size, tables rebuilt as
Markdown tables, lists and bold. Our code then:
  1. cleans the text (ligatures, invisible characters, words split across lines, bold inside headings),
  2. removes headers and footers: lines that repeat at the top or bottom of most pages,
  3. flags scanned pages (an image but almost no text), which need OCR to be read.

Why we repair headings: PyMuPDF4LLM returns an EMPTY heading ("## ") when the heading contains a ligature
("Office", "Profit"; PDFs often store "ffi" and "fi" as one glyph). It tells us where each heading box is, so we
read the text inside that box again ourselves.

Why we remove headers and footers ourselves: PyMuPDF4LLM's own option (header=False, footer=False) also
dropped real one-line content in our tests. Losing text silently is worse than keeping a footer, so we only
remove a line when it repeats across pages.

The result stays in memory; the chunker cuts it into pieces and only the chunks are saved.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

import pymupdf
import pymupdf4llm

# Saved on each document, so we know which PDFs to parse again after we improve the parser.
PARSER_VERSION = f"pymupdf4llm-{pymupdf4llm.VERSION}+clean-1"

SCANNED_MAX_CHARS = 20  # a page with an image and fewer characters than this is treated as a scan
EDGE_LINES = 3  # how many lines at the top and at the bottom of a page can be a header or footer
REPEAT_SHARE = 0.5  # a line on at least half the pages (and at least 3) is a header or footer
MAX_HEADER_CHARS = 100  # headers and footers are short; a long line is never removed
NUMBERED_MAX_WORDS = 5  # only short lines may differ in their numbers ("Acme - page 3"); longer ones must match exactly

INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"))  # soft hyphen, zero-width characters
PAGE_NUMBER = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.IGNORECASE)  # "4", "Page 4", "4 of 50", "4/50"


@dataclass
class ParsedPage:
    number: int  # 1-based, as people count pages
    markdown: str
    scanned: bool = False


@dataclass
class ParsedDocument:
    pages: list[ParsedPage]
    removed_lines: list[str] = field(default_factory=list)  # headers and footers we took out, for the logs

    @property
    def scanned_pages(self) -> list[int]:
        return [page.number for page in self.pages if page.scanned]

    @property
    def characters(self) -> int:
        return sum(len(page.markdown) for page in self.pages)


def clean_text(text: str) -> str:
    """Fix what PDFs do to text, without changing its meaning."""
    text = unicodedata.normalize("NFKC", text)  # ligatures: "ﬁ" becomes "fi", full-width letters become normal
    text = text.translate(INVISIBLE)
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)  # "infor-\nmation" becomes "information"
    lines = []
    for line in text.splitlines():
        line = line.rstrip()
        heading = re.match(r"^(#{1,6}) +\*\*(.+?)\*\* *$", line)
        if heading:  # "## **Refunds**" becomes "## Refunds": a heading is already bold
            line = f"{heading.group(1)} {heading.group(2)}"
        lines.append(line)
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _line_key(line: str, numbers_match: bool = False) -> str:
    """Lines that count as "the same" on different pages get the same key.

    numbers_match=True turns numbers into '#', so "Acme - page 3" and "Acme - page 4" match. That is only used
    for short lines in the very first or last position of a page: "Text of part 1." in the middle of a page is
    content, not a footer.
    """
    line = " ".join(re.sub(r"[*_`]", " ", line).lower().split())
    return re.sub(r"\d+", "#", line) if numbers_match else line


def _can_be_header(line: str) -> bool:
    """Headings and table rows are content, never a header or footer, even when they repeat."""
    return bool(line) and len(line) <= MAX_HEADER_CHARS and not line.startswith(("#", "|"))


def _candidates(lines: list[str]) -> list[tuple[int, str]]:
    """(position, key) for every line that could be a header or footer.

    Exact keys for the first and last few non-empty lines; numbered keys only for the very first and very last
    line, and only when it is short.
    """
    filled = [i for i, line in enumerate(lines) if _can_be_header(lines[i].strip())]
    edges = sorted(set(filled[:EDGE_LINES] + filled[-EDGE_LINES:]))
    result = [(i, _line_key(lines[i])) for i in edges]
    for i in {filled[0], filled[-1]} if filled else ():
        if len(lines[i].split()) <= NUMBERED_MAX_WORDS:
            result.append((i, "numbered:" + _line_key(lines[i], numbers_match=True)))
    return result


def remove_headers_and_footers(pages: list[str]) -> tuple[list[str], list[str]]:
    """Remove page numbers, and short lines that repeat at the top or bottom of most pages."""
    split = [page.splitlines() for page in pages]
    seen = Counter()
    for lines in split:
        seen.update({key for _, key in _candidates(lines)})
    needed = max(3, REPEAT_SHARE * len(pages))
    repeated = {key for key, count in seen.items() if count >= needed}

    removed: list[str] = []
    result: list[str] = []
    for lines in split:
        drop = {i for i, key in _candidates(lines) if key in repeated or PAGE_NUMBER.match(lines[i].strip())}
        if all(i in drop for i, line in enumerate(lines) if line.strip()):
            drop = set()  # never empty a page: a page that is only "Slide 3" is content, not a footer
        removed.extend(lines[i].strip() for i in drop)
        result.append("\n".join(line for i, line in enumerate(lines) if i not in drop))
    return result, sorted(set(removed))


EMPTY_HEADING = re.compile(r"^\s*(#{1,6})\s*$")


def repair_empty_headings(page: pymupdf.Page, chunk: dict) -> str:
    """Fill headings the library left empty, by reading the text inside each heading's box.

    Each layout box has a class and `pos`, its (start, end) in the page's Markdown. We go from the end of the
    text backwards, so replacing one heading never shifts the positions of the ones before it.
    """
    text = chunk["text"]
    boxes = [b for b in chunk.get("page_boxes", []) if b.get("class") in ("title", "section-header") and b.get("pos")]
    for box in sorted(boxes, key=lambda b: b["pos"][0], reverse=True):
        start, end = box["pos"]
        empty = EMPTY_HEADING.match(text[start:end])
        if not empty:
            continue
        words = " ".join(page.get_text("text", clip=pymupdf.Rect(box["bbox"])).split())
        if words:
            text = f"{text[:start]}{empty.group(1)} {words}\n\n{text[end:]}"
    return text


def parse_pdf(pdf: pymupdf.Document) -> ParsedDocument:
    """Parse an open PDF into clean Markdown pages. CPU work: call it through asyncio.to_thread."""
    chunks = pymupdf4llm.to_markdown(
        pdf,
        page_chunks=True,  # one result per page, so every piece of text keeps its page number
        header=True,  # keep everything: we remove headers and footers ourselves (see the top of this file)
        footer=True,
        use_ocr=False,  # scanned pages are flagged, not read, for now
    )
    texts = [clean_text(repair_empty_headings(pdf[i], chunk)) for i, chunk in enumerate(chunks)]
    texts, removed = remove_headers_and_footers(texts)
    pages = []
    for number, text in enumerate(texts, start=1):
        text = clean_text(text)
        has_image = bool(pdf[number - 1].get_images())
        pages.append(ParsedPage(number=number, markdown=text, scanned=has_image and len(text) < SCANNED_MAX_CHARS))
    return ParsedDocument(pages=pages, removed_lines=removed)
