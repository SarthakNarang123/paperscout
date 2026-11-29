"""Section-aware PDF parsing with PyMuPDF.

Strategy
--------
1. Read text *blocks* per page in content-stream order (for LaTeX PDFs this
   follows two-column reading order far better than geometric sorting).
2. A block is a section heading if it is short and either matches a numbered
   heading pattern (``3.2 Dense Retrieval``) or a known unnumbered heading
   (``Abstract``, ``Introduction`` ...), *and* its font is bold or larger than
   the body text.
3. Everything from "References"/"Bibliography" onward is dropped: reference
   lists are dense with retrieval-like vocabulary and pollute search results.
   Appendices after the references are therefore dropped too (a known
   limitation, recorded in docs/notes.md).
"""

from __future__ import annotations

import re
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

# "3 Results", "3.2 Dense Retrieval", "A.1 Prompts", "IV. EXPERIMENTS"
NUMBERED = re.compile(
    r"^(?:[1-9]\d?(?:\.\d{1,2}){0,2}|[A-H](?:\.\d{1,2}){1,2}|[A-H]|[IVX]{1,4})\.?\s+[A-Z][A-Za-z]{2,}[\w\-:,&'() ]{0,70}$"
)
UNNUMBERED = {
    "abstract", "introduction", "related work", "related works", "background", "method",
    "methods", "methodology", "approach", "experiments", "experimental setup", "results",
    "discussion", "analysis", "conclusion", "conclusions", "limitations", "ethics statement",
    "acknowledgments", "acknowledgements", "appendix", "evaluation", "future work",
    "conclusion and future work", "conclusions and future work",
}
STOP = {"references", "bibliography", "reference"}


@dataclass
class Section:
    title: str
    text: str


@dataclass
class ParsedPaper:
    arxiv_id: str
    title: str
    sections: list[Section] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ParsedPaper":
        return cls(d["arxiv_id"], d["title"], [Section(**s) for s in d["sections"]])


def clean_block(text: str) -> str:
    """Join wrapped lines and undo end-of-line hyphenation inside one block."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "retriev-\nal" -> "retrieval"
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def heading_key(text: str) -> str:
    """Lower-cased heading without its number: "3.1 Results" -> "results"."""
    return re.sub(r"^(?:[\dA-H]+(?:\.\d+)*|[IVX]+)\.?\s+", "", text.strip()).lower()


def is_heading(text: str, size: float, bold: bool, body_size: float) -> bool:
    """Decide whether a cleaned block is a section heading."""
    if not text or len(text) > 80:
        return False
    if not (bold or size > body_size + 0.5):
        return False
    key = heading_key(text)
    return bool(NUMBERED.match(text)) or key in UNNUMBERED or key in STOP


def _blocks(doc: pymupdf.Document):
    """Yield (text, max_font_size, all_bold) for every text block."""
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            if b.get("type") != 0:
                continue
            lines, sizes, bold = [], [], True
            for line in b["lines"]:
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                lines.append("".join(s["text"] for s in line["spans"]))
                sizes.extend(s["size"] for s in spans)
                bold &= all(bool(s["flags"] & 16) or "Bold" in s["font"] for s in spans)
            if lines:
                yield "\n".join(lines), max(sizes), bold


def parse_pdf(path: Path, arxiv_id: str, title: str = "") -> ParsedPaper:
    """Parse a PDF into titled sections. Text before the first heading is "Front matter"."""
    with pymupdf.open(path) as doc:
        blocks = list(_blocks(doc))
    if not blocks:
        return ParsedPaper(arxiv_id, title, [])
    # Body font size: most common size, weighting each block by its length.
    body_size = statistics.mode(
        round(s, 1) for t, s, _ in blocks for _ in range(len(t) // 50 + 1)
    )
    sections: list[Section] = [Section("Front matter", "")]
    for raw, size, bold in blocks:
        text = clean_block(raw)
        if is_heading(text, size, bold, body_size):
            if heading_key(text) in STOP:
                break
            sections.append(Section(text, ""))
        elif len(text) > 1:
            sec = sections[-1]
            sec.text = f"{sec.text}\n\n{text}" if sec.text else text
    sections = [s for s in sections if len(s.text.split()) >= 5]
    return ParsedPaper(arxiv_id, title, sections)
