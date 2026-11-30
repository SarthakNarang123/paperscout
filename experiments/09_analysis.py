"""Phase-2 analysis from saved per-query ranks (no models needed).

A. Name split: does a question mention the paper's system name? A system name
   is the title prefix before ":" when that prefix has at most 4 words (e.g.
   "RARE: Retrieval-Augmented ..." -> "RARE"). Matching ignores case and
   hyphens. Metrics are then reported per subset, so we can see how much of
   BM25's lead comes from questions that hand it a rare, exact token.

B. Paired significance between configurations (same 103 questions):
   * recall@5 (binary): exact McNemar test (two-sided binomial on discordant pairs)
   * MRR@10: Wilcoxon signed-rank test + paired-bootstrap 95% CI of the difference
   p-values get a Holm-Bonferroni correction across the whole family of comparisons.

    python experiments/09_analysis.py
Outputs: results/name_split.csv, results/significance.csv
"""

from __future__ import annotations

import csv
import json
import re

import numpy as np
from scipy.stats import binomtest, wilcoxon

from paperscout.config import MANIFEST_PATH, QA_PATH, RESULTS_DIR
from paperscout.eval.qa import load_qa

rng = np.random.default_rng(0)


def system_name(title: str) -> str | None:
    if ":" not in title:
        return None
    prefix = title.split(":")[0].strip()
    return prefix if len(prefix.split()) <= 4 else None


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower().replace("-", ""))


def names_system(question: str, title: str) -> bool:
    name = system_name(title)
    return bool(name) and norm(name) in norm(question)


def r_at(ranks, k=5):
    return np.array([r is not None and r <= k for r in ranks], dtype=float)


def rr(ranks, k=10):
    return np.array([1.0 / r if r is not None and r <= k else 0.0 for r in ranks])


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj, running = [0.0] * len(pvals), 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - i) * pvals[idx]))
        adj[idx] = running
    return adj


def main() -> None:
    qa = load_qa(QA_PATH)
    titles = {p["arxiv_id"]: p["title"] for p in json.loads(MANIFEST_PATH.read_text("utf-8"))["papers"]}
    named = np.array([names_system(q.question, titles[q.paper_id]) for q in qa])
    runs = json.loads((RESULTS_DIR / "per_query_ranks.json").read_text("utf-8"))["first_relevant_rank"]
    p2_path = RESULTS_DIR / "phase2_per_query_ranks.json"
    if p2_path.exists():
        runs |= {f"p2|{k}": v for k, v in json.loads(p2_path.read_text("utf-8"))["first_relevant_rank"].items()}

    # ---- A. name split (section chunking, all phase-1 configs) ----
    split_rows = []
    for cfg, ranks in runs.items():
        if not cfg.startswith("section|"):
            continue
        row = {"config": cfg.removeprefix("section|"), "n_named": int(named.sum()), "n_unnamed": int((~named).sum())}
        for tag, mask in (("named", named), ("unnamed", ~named)):
            row[f"recall@5_{tag}"] = round(float(r_at(ranks)[mask].mean()), 3)
            row[f"mrr@10_{tag}"] = round(float(rr(ranks)[mask].mean()), 3)
        split_rows.append(row)
    with open(RESULTS_DIR / "name_split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(split_rows[0]))
        w.writeheader()
        w.writerows(split_rows)
    print(f"{named.sum()} of {len(qa)} questions name the system")
    for r in split_rows:
        print(r)

    # ---- B. paired significance ----
    pairs = [
        ("section|bm25|none", "section|dense-minilm|none"),
        ("section|bm25|none", "section|dense-bge|none"),
        ("section|dense-bge|none", "section|dense-minilm|none"),
        ("section|bm25|none", "section|hybrid-minilm|none"),
        ("section|bm25|none", "section|hybrid-bge|none"),
        ("section|bm25|ce", "section|bm25|none"),
        ("section|hybrid-minilm|ce", "section|bm25|none"),
        ("section|hybrid-minilm|ce", "section|hybrid-minilm|none"),
        ("section|bm25|none", "fixed|bm25|none"),
        ("section|hybrid-minilm|ce", "fixed|hybrid-minilm|ce"),
    ]
    if p2_path.exists():
        pairs += [("p2|wrrf-minilm-w3", "p2|wrrf-minilm-w1"), ("p2|wrrf-bge-w3", "p2|wrrf-bge-w1"),
                  ("p2|headers-bm25", "p2|noheaders-bm25"),
                  ("p2|headers-dense-minilm", "p2|noheaders-dense-minilm"),
                  ("p2|bm25-ce-depth20", "p2|bm25-ce-depth50"), ("p2|bm25-ce-depth100", "p2|bm25-ce-depth50")]
    rows = []
    for a, b in pairs:
        ra, rb = runs[a], runs[b]
        ha, hb = r_at(ra), r_at(rb)
        a_only, b_only = int(((ha == 1) & (hb == 0)).sum()), int(((ha == 0) & (hb == 1)).sum())
        p_mcnemar = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
        da = rr(ra) - rr(rb)
        p_wil = wilcoxon(da).pvalue if np.any(da != 0) else 1.0
        boots = da[rng.integers(0, len(da), (2000, len(da)))].mean(axis=1)
        rows.append({"a": a, "b": b,
                     "recall@5_a": round(ha.mean(), 3), "recall@5_b": round(hb.mean(), 3),
                     "a_only_hits": a_only, "b_only_hits": b_only, "p_mcnemar": p_mcnemar,
                     "mrr_diff": round(float(da.mean()), 3),
                     "mrr_diff_ci": f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]",
                     "p_wilcoxon": p_wil})
    all_p = [r["p_mcnemar"] for r in rows] + [r["p_wilcoxon"] for r in rows]
    adj = holm(all_p)
    for i, r in enumerate(rows):
        r["p_mcnemar_holm"] = round(adj[i], 4)
        r["p_wilcoxon_holm"] = round(adj[len(rows) + i], 4)
        r["p_mcnemar"], r["p_wilcoxon"] = round(r["p_mcnemar"], 4), round(r["p_wilcoxon"], 4)
    with open(RESULTS_DIR / "significance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["a"], "vs", r["b"], r["a_only_hits"], r["b_only_hits"], r["p_mcnemar_holm"], r["mrr_diff"], r["mrr_diff_ci"], r["p_wilcoxon_holm"])


if __name__ == "__main__":
    main()
