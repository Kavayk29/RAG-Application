"""Build the eval PDFs from evals/corpus_src/*.html into evals/corpus/*.pdf.

The PDFs are committed, so every eval run reads exactly the same files. Run this only after changing a
source file, then re-check the golden set (tests/test_golden_set.py):

    python -m evals.build_corpus

Quillbridge Analytics is a made-up company. Every fact is invented, so a model can't answer from memory:
only retrieval can find the answer.
"""

from pathlib import Path

import pymupdf

ROOT = Path(__file__).parent
SOURCE = ROOT / "corpus_src"
OUTPUT = ROOT / "corpus"

PAGE = pymupdf.paper_rect("a4")
WHERE = PAGE + (60, 60, -60, -60)  # 60 pt margins
CSS = """
* { font-family: sans-serif; font-size: 10.5pt; line-height: 1.35; }
h1 { font-size: 18pt; margin-bottom: 8pt; }
h2 { font-size: 13pt; margin-top: 12pt; margin-bottom: 4pt; }
p { margin-bottom: 6pt; }
table { border-collapse: collapse; margin-bottom: 8pt; }
th, td { border: 0.5pt solid #888; padding: 3pt 5pt; text-align: left; }
th { font-weight: bold; }
"""


def build(source: Path, target: Path) -> int:
    """One HTML file to one PDF, flowing over as many pages as it needs. Returns the page count."""
    story = pymupdf.Story(html=source.read_text(encoding="utf-8"), user_css=CSS)
    writer = pymupdf.DocumentWriter(str(target))
    pages, more = 0, True
    while more:
        device = writer.begin_page(PAGE)
        more, _ = story.place(WHERE)
        story.draw(device)
        writer.end_page()
        pages += 1
    writer.close()
    return pages


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    for source in sorted(SOURCE.glob("*.html")):
        target = OUTPUT / f"{source.stem}.pdf"
        print(f"{target.name}: {build(source, target)} pages")


if __name__ == "__main__":
    main()
