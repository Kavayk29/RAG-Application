"""Chunking: cut a parsed PDF into pieces small enough to search well, each knowing where it came from.

Rules (the usual production recipe):
  1. Structure first: a chunk never crosses into a new section (a Markdown heading starts a new one).
  2. Long sections are cut at natural breaks: between blocks (paragraphs, tables), else between lines,
     else between sentences, else between words. A word is never cut in half.
  3. Overlap: a chunk that continues a section starts with the last ~60 tokens of the one before, so a sentence
     on the boundary is whole in at least one chunk.
  4. Tables stay whole. A table too big for one chunk is split by rows, with its header row repeated on each piece.
  5. Each chunk starts with its heading path ("Acme Report > 3 Refunds"), so it carries its context.
  6. A tiny leftover at the end of a section joins the chunk before it.
  7. Each chunk keeps the pages it covers (page_start, page_end) for citations.

Sizes are in tokens, counted locally with tiktoken. Its vocabulary is not Gemini's, but it is within ~10%,
and the 512 cap is far under the embedding model's ~2,048 limit, so the difference never matters.
"""

import functools
import logging
import re
from dataclasses import dataclass

from app.parsing import ParsedPage

logger = logging.getLogger("app.chunking")

TARGET_TOKENS = 400  # aim for this
MAX_TOKENS = 512  # never more than this
OVERLAP_TOKENS = 60  # about 15% of a chunk
MIN_TOKENS = 50  # a smaller leftover joins the chunk before it

HEADING = re.compile(r"^(#{1,6}) +(.+)$")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


@functools.cache
def _encoding():
    """tiktoken's vocabulary, loaded once. It is downloaded on first use and cached on disk."""
    try:
        import tiktoken

        return tiktoken.get_encoding("o200k_base")
    except Exception:  # no network on first use: estimate instead of failing the whole PDF
        logger.warning("tiktoken unavailable, estimating tokens as characters / 4", exc_info=True)
        return None


def count_tokens(text: str) -> int:
    encoding = _encoding()
    if encoding is None:
        return max(1, len(text) // 4) if text else 0
    return len(encoding.encode(text, disallowed_special=()))


@dataclass
class Chunk:
    position: int  # 1, 2, 3... in reading order within the PDF
    page_start: int
    page_end: int
    heading_path: str  # "Acme Report > 3 Refunds", or "" before the first heading
    text: str  # the heading path, a blank line, then the Markdown body: this is what gets searched
    token_count: int


@dataclass
class _Block:
    """One paragraph, list or table from a page."""

    page: int
    text: str
    is_table: bool = False


# ---------- step 1: pages into sections ----------

def _blocks(page: ParsedPage) -> list[_Block | tuple[int, str]]:
    """A page's Markdown as blocks; a heading comes back as (level, title)."""
    result: list[_Block | tuple[int, str]] = []
    for part in re.split(r"\n\s*\n", page.markdown):
        part = part.strip()
        if not part:
            continue
        heading = HEADING.match(part) if "\n" not in part else None
        if heading:
            result.append((len(heading.group(1)), heading.group(2).strip()))
        else:
            lines = part.splitlines()
            result.append(_Block(page.number, part, is_table=all(line.lstrip().startswith("|") for line in lines)))
    return result


def _sections(pages: list[ParsedPage]) -> list[tuple[str, list[_Block]]]:
    """Group blocks under their heading path. A section with no text of its own (a heading straight
    after another heading) adds nothing: its heading still shows in the paths below it."""
    sections: list[tuple[str, list[_Block]]] = []
    path: list[tuple[int, str]] = []  # the headings above the current text, outermost first
    current: list[_Block] = []

    def close():
        if current:
            sections.append((" > ".join(title for _, title in path), list(current)))
            current.clear()

    for page in pages:
        for item in _blocks(page):
            if isinstance(item, tuple):
                close()
                level, title = item
                path = [(lvl, t) for lvl, t in path if lvl < level] + [(level, title)]
            else:
                current.append(item)
    close()
    return sections


# ---------- step 2: blocks too big for one chunk ----------

def _split_table(block: _Block, budget: int) -> list[_Block]:
    """Split a big table by rows; every piece repeats the header row (and the |---| line under it)."""
    lines = block.text.splitlines()
    header = lines[:2] if len(lines) > 1 and set(lines[1].replace("|", "").strip()) <= set("-: ") else lines[:1]
    rows = lines[len(header):]
    pieces, current = [], list(header)
    for row in rows:
        if len(current) > len(header) and count_tokens("\n".join(current + [row])) > budget:
            pieces.append(_Block(block.page, "\n".join(current), is_table=True))
            current = list(header)
        current.append(row)
    pieces.append(_Block(block.page, "\n".join(current), is_table=True))
    return pieces


def _split_text(text: str, budget: int) -> list[str]:
    """Split text at the biggest natural break that works: lines, then sentences, then words."""
    if count_tokens(text) <= budget:
        return [text]
    for separator, parts in (("\n", text.splitlines()), (" ", SENTENCE_END.split(text)), (" ", text.split())):
        if len(parts) < 2:
            continue
        pieces, current = [], ""
        for part in parts:
            joined = f"{current}{separator}{part}" if current else part
            if current and count_tokens(joined) > budget:
                pieces.append(current)
                current = part
            else:
                current = joined
        pieces.append(current)
        # A piece can still be too big (one very long sentence): split it again with the next, finer break.
        return [small for piece in pieces for small in _split_text(piece, budget)]
    return [text]  # one enormous "word": nothing left to split on


def _fit(block: _Block, text_budget: int, table_budget: int) -> list[_Block]:
    """Split a block that is too big. Text is cut to leave room for the overlap that will join it, so
    overlap + piece lands near the target. A table can't take an overlap, so its pieces may be bigger."""
    if block.is_table:
        return _split_table(block, table_budget) if count_tokens(block.text) > table_budget else [block]
    if count_tokens(block.text) <= table_budget:
        return [block]
    return [_Block(block.page, piece) for piece in _split_text(block.text, text_budget)]


# ---------- step 3: pack blocks into chunks ----------

def _tail(text: str, tokens: int) -> str:
    """The last whole sentences of text that fit in `tokens`: the overlap carried into the next chunk."""
    tail = ""
    for sentence in reversed(SENTENCE_END.split(text)):
        candidate = f"{sentence} {tail}".strip()
        if count_tokens(candidate) > tokens:
            break
        tail = candidate
    return tail


def _pack(path: str, blocks: list[_Block]) -> list[tuple[str, list[int]]]:
    """Pack one section's blocks into chunk bodies. Returns (body, pages) pairs."""
    header_tokens = count_tokens(path) + 2 if path else 0
    target = TARGET_TOKENS - header_tokens
    cap = MAX_TOKENS - header_tokens - OVERLAP_TOKENS  # a piece this size plus an overlap still fits under MAX
    pieces = [piece for block in blocks for piece in _fit(block, target - OVERLAP_TOKENS, cap)]

    chunks: list[tuple[str, list[int]]] = []
    body: list[str] = []
    pages: list[int] = []
    starts_with_overlap = False
    for piece in pieces:
        candidate = "\n\n".join(body + [piece.text])
        if body and count_tokens(candidate) > target:
            chunks.append(("\n\n".join(body), pages))
            last = body[-1]
            # Overlap from text only: repeating half a table without its header row would only confuse.
            overlap = "" if last.lstrip().startswith("|") or piece.is_table else _tail(last, OVERLAP_TOKENS)
            body, pages = ([overlap] if overlap else []), (pages[-1:] if overlap else [])
            starts_with_overlap = bool(overlap)
        body.append(piece.text)
        pages.append(piece.page)
    if body:
        text = "\n\n".join(body)
        if chunks and count_tokens(text) < MIN_TOKENS:  # a tiny leftover joins the chunk before it
            previous, previous_pages = chunks[-1]
            new_text = body[1:] if starts_with_overlap else body  # the overlap is already in the chunk before
            merged = "\n\n".join([previous, *new_text])
            if count_tokens(merged) + header_tokens <= MAX_TOKENS:
                chunks[-1] = (merged, previous_pages + pages)
                return chunks
        chunks.append((text, pages))
    return chunks


def chunk_document(pages: list[ParsedPage]) -> list[Chunk]:
    """Cut a parsed PDF into chunks, in reading order. CPU work: call it through asyncio.to_thread."""
    chunks: list[Chunk] = []
    for path, blocks in _sections(pages):
        for body, body_pages in _pack(path, blocks):
            text = f"{path}\n\n{body}" if path else body
            chunks.append(
                Chunk(
                    position=len(chunks) + 1,
                    page_start=min(body_pages),
                    page_end=max(body_pages),
                    heading_path=path,
                    text=text,
                    token_count=count_tokens(text),
                )
            )
    return chunks
