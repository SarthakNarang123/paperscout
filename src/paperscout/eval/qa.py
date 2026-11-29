"""Labeled QA set: questions with a gold paper and a verbatim gold evidence span.

Labels are attached to *text*, not to chunk ids, so the same QA set can grade
every chunking strategy: a chunk is relevant if it comes from the gold paper
and contains at least ``min_overlap`` of the evidence span's word trigrams.
The trigram rule tolerates an evidence sentence that is split across two
chunks (both halves count) and minor whitespace/hyphenation differences.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from paperscout.ingest.chunking import Chunk


@dataclass
class QAItem:
    qid: str
    question: str
    paper_id: str
    evidence: str       # verbatim span copied from the parsed paper text
    answer: str = ""    # short reference answer (for answer-level eval)


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def trigrams(words: list[str]) -> set[tuple[str, ...]]:
    if len(words) < 3:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def evidence_overlap(evidence: str, text: str) -> float:
    """Fraction of the evidence's word trigrams that occur in ``text``."""
    ev = trigrams(norm_words(evidence))
    return len(ev & trigrams(norm_words(text))) / len(ev) if ev else 0.0


def is_relevant(item: QAItem, chunk: Chunk, min_overlap: float = 0.5) -> bool:
    return chunk.paper_id == item.paper_id and evidence_overlap(item.evidence, chunk.text) >= min_overlap


def load_qa(path: Path) -> list[QAItem]:
    return [QAItem(**json.loads(line)) for line in path.read_text("utf-8").splitlines() if line.strip()]


def save_qa(items: list[QAItem], path: Path) -> None:
    path.write_text("".join(json.dumps(asdict(i), ensure_ascii=False) + "\n" for i in items), "utf-8")
