"""Minimal arXiv API client: search, parse the Atom feed, download PDFs.

arXiv asks API users to wait ~3 s between requests, so every network call
goes through :func:`_polite_get`. We parse the Atom XML with the standard
library instead of adding a dependency.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

API_URL = "https://export.arxiv.org/api/query"
PDF_URL = "https://arxiv.org/pdf/{arxiv_id}"
USER_AGENT = "paperscout/0.1 (academic RAG research project)"
ATOM = "{http://www.w3.org/2005/Atom}"
DELAY_S = 3.0
_last_request = 0.0


@dataclass
class PaperMeta:
    """Metadata for one arXiv paper, as returned by the API."""

    arxiv_id: str        # versionless id, e.g. "2312.10997"
    title: str
    authors: list[str]
    abstract: str
    published: str       # ISO date
    categories: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _polite_get(url: str, params: dict | None = None, timeout: float = 60) -> httpx.Response:
    """GET with arXiv's requested rate limit and a few retries."""
    global _last_request
    for attempt in range(4):
        wait = DELAY_S - (time.time() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.time()
        try:
            r = httpx.get(url, params=params, timeout=timeout, follow_redirects=True,
                          headers={"User-Agent": USER_AGENT})
            if r.status_code == 200:
                return r
        except httpx.HTTPError:
            pass
        time.sleep(DELAY_S * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}")


def _clean(text: str) -> str:
    return " ".join(text.split())


def parse_feed(xml_text: str) -> list[PaperMeta]:
    """Parse an arXiv Atom feed into :class:`PaperMeta` records."""
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = entry.findtext(f"{ATOM}id", "")
        # "http://arxiv.org/abs/2312.10997v5" -> "2312.10997"
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1].split("v")[0] if "/abs/" in raw_id else raw_id
        papers.append(PaperMeta(
            arxiv_id=arxiv_id,
            title=_clean(entry.findtext(f"{ATOM}title", "")),
            authors=[_clean(a.findtext(f"{ATOM}name", "")) for a in entry.findall(f"{ATOM}author")],
            abstract=_clean(entry.findtext(f"{ATOM}summary", "")),
            published=entry.findtext(f"{ATOM}published", "")[:10],
            categories=[c.get("term", "") for c in entry.findall(f"{ATOM}category")],
        ))
    return papers


def search(query: str, max_results: int = 200, page_size: int = 100) -> list[PaperMeta]:
    """Run an arXiv API search, paging until ``max_results`` are collected."""
    out: list[PaperMeta] = []
    start = 0
    while len(out) < max_results:
        n = min(page_size, max_results - len(out))
        r = _polite_get(API_URL, params={"search_query": query, "start": start,
                                         "max_results": n, "sortBy": "relevance"})
        page = parse_feed(r.text)
        if not page:
            break
        out.extend(page)
        start += n
    return out[:max_results]


def download_pdf(arxiv_id: str, dest_dir: Path) -> Path:
    """Download one PDF (skipped if already present). Returns the file path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{arxiv_id}.pdf"
    if path.exists() and path.stat().st_size > 10_000:
        return path
    r = _polite_get(PDF_URL.format(arxiv_id=arxiv_id), timeout=120)
    if not r.content.startswith(b"%PDF"):
        raise RuntimeError(f"{arxiv_id}: response is not a PDF")
    path.write_bytes(r.content)
    return path
