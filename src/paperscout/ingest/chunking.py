"""Three chunking strategies, all producing :class:`Chunk` objects.

Sizes are counted in whitespace-separated words (a tokenizer-free proxy;
200 words is roughly 260 WordPiece tokens, so the dense encoder truncates
the tail of a full-size chunk while BM25 still sees all of it).

* ``fixed``     sliding window over the whole paper, ignores structure.
* ``recursive`` split on paragraphs, then sentences, then words, and greedily
                pack pieces back up to the size limit (LangChain-style),
                across the whole paper.
* ``section``   like ``recursive`` but never crosses a section boundary, so
                every chunk belongs to exactly one section.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from paperscout.ingest.pdf import ParsedPaper

STRATEGIES = ("fixed", "recursive", "section")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


@dataclass
class Chunk:
    chunk_id: str  # "<arxiv_id>::<strategy>::<n>"
    paper_id: str
    paper_title: str
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def n_words(text: str) -> int:
    return len(text.split())


def fixed_windows(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """Sliding windows of ``size`` words; neighbours share ``overlap`` words."""
    if size <= overlap:
        raise ValueError("size must exceed overlap")
    words = text.split()
    out = []
    for start in range(0, len(words), size - overlap):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


def recursive_split(text: str, size: int = 200) -> list[str]:
    """Split into pieces of at most ``size`` words, preferring coarse separators.

    Paragraphs (blank lines) are tried first, then sentences, then raw word
    windows. Adjacent small pieces are then greedily merged up to ``size``.
    """

    def split(piece: str, level: int) -> list[str]:
        if n_words(piece) <= size:
            return [piece]
        if level == 0:
            parts = [p for p in piece.split("\n\n") if p.strip()]
        elif level == 1:
            parts = SENT_SPLIT.split(piece)
        else:
            return fixed_windows(piece, size, overlap=0)
        if len(parts) == 1:
            return split(piece, level + 1)
        return [s for p in parts for s in split(p, level + 1)]

    merged: list[str] = []
    for piece in split(text, 0):
        if merged and n_words(merged[-1]) + n_words(piece) <= size:
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return [" ".join(m.split()) for m in merged if m.strip()]


def _section_of_each_word(paper: ParsedPaper) -> list[str]:
    return [sec.title for sec in paper.sections for _ in range(n_words(sec.text))]


def chunk_paper(paper: ParsedPaper, strategy: str, size: int = 200) -> list[Chunk]:
    """Chunk one parsed paper with the named strategy."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    pieces: list[tuple[str, str]] = []  # (section title, text)
    if strategy == "section":
        for sec in paper.sections:
            pieces += [(sec.title, t) for t in recursive_split(sec.text, size)]
    else:
        overlap = 40
        texts = (fixed_windows(paper.full_text, size, overlap) if strategy == "fixed"
                 else recursive_split(paper.full_text, size))
        labels = _section_of_each_word(paper)
        cursor = 0  # index of the chunk's first word in the paper
        for t in texts:
            label = labels[min(cursor, len(labels) - 1)] if labels else ""
            pieces.append((label, t))
            cursor += n_words(t) - (overlap if strategy == "fixed" else 0)
    return [
        Chunk(f"{paper.arxiv_id}::{strategy}::{i}", paper.arxiv_id, paper.title, sec, text)
        for i, (sec, text) in enumerate(pieces)
    ]
