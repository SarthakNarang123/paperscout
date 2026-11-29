"""Citation verifier: does each cited chunk actually support the sentence citing it?

The answer is split into sentences; each sentence's ``[n]`` markers name the
context chunks it cites. A natural-language-inference (NLI) cross-encoder
scores P(entailment | premise, hypothesis = sentence without markers), where
the premise is each 2-sentence window of the cited chunk and the best window
wins. A citation is "supported" if that probability >= ``threshold``.
A sentence with several citations is supported if any cited chunk entails it.

Using a separate NLI model (not the answering LLM) keeps the check
independent of the generator, and works with no LLM at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from paperscout.config import limit_threads

NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
CITE = re.compile(r"\[(\d+)\]")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(])")
_MODEL = None


@dataclass
class ClaimCheck:
    sentence: str
    cited: list[int]          # 1-based context indices
    entail_prob: float        # best entailment probability over cited chunks
    supported: bool


def split_claims(answer: str) -> list[tuple[str, list[int]]]:
    """Split an answer into (sentence without markers, cited indices) pairs.

    A citation placed after the final period ("... works. [2]") is attached to
    the preceding sentence.
    """
    answer = re.sub(r"\.\s*((?:\[\d+\]\s*)+)", lambda m: " " + m.group(1).strip() + ". ", answer)
    out = []
    for s in SENT.split(answer.strip()):
        cites = [int(c) for c in CITE.findall(s)]
        text = " ".join(CITE.sub("", s).split()).replace(" .", ".")
        if text:
            out.append((text, cites))
    return out


def _nli():
    global _MODEL
    if _MODEL is None:
        limit_threads()
        from sentence_transformers import CrossEncoder

        _MODEL = CrossEncoder(NLI_MODEL, device="cpu", max_length=512)
    return _MODEL


def entailment_probs(pairs: list[tuple[str, str]]) -> np.ndarray:
    """P(entailment) for (premise, hypothesis) pairs."""
    if not pairs:
        return np.zeros(0)
    model = _nli()
    logits = np.asarray(model.predict(pairs, batch_size=16))
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    # Label order is read from the model config, not assumed.
    id2label = {i: l.lower() for i, l in model.model.config.id2label.items()}
    ent = next(i for i, l in id2label.items() if l.startswith("entail"))
    return probs[:, ent]


def premise_windows(text: str, size: int = 2) -> list[str]:
    """Overlapping windows of ``size`` consecutive sentences (stride 1).

    Small NLI models are trained on short premises; given a whole 200-word
    chunk they under-predict entailment even for a sentence copied verbatim
    from it (we measured P(entail) = 0.47 in that case). Scoring the claim
    against short windows and taking the max is the zero-shot SummaC
    approach (Laban et al., TACL 2022).
    """
    sents = [s for s in SENT.split(text) if s.strip()]
    if len(sents) <= size:
        return [text]
    return [" ".join(sents[i:i + size]) for i in range(len(sents) - size + 1)]


def verify(answer: str, contexts: list[str], threshold: float = 0.5) -> list[ClaimCheck]:
    """Check every cited claim in ``answer`` against the cited ``contexts`` (1-based)."""
    claims = split_claims(answer)
    pairs, owners = [], []
    for ci, (sent, cites) in enumerate(claims):
        for c in cites:
            if 1 <= c <= len(contexts):
                for window in premise_windows(contexts[c - 1]):
                    pairs.append((window, sent))
                    owners.append(ci)
    probs = entailment_probs(pairs)
    best = [0.0] * len(claims)
    for ci, p in zip(owners, probs):
        best[ci] = max(best[ci], float(p))
    return [ClaimCheck(s, c, best[i], bool(c) and best[i] >= threshold)
            for i, (s, c) in enumerate(claims)]


def citation_precision(checks: list[ClaimCheck]) -> float:
    """Fraction of cited sentences whose citation is supported (NaN if none cited)."""
    cited = [c for c in checks if c.cited]
    return sum(c.supported for c in cited) / len(cited) if cited else float("nan")
