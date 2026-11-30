"""Phase-2 figures from results/phase2_ablations.csv and results/retrieval_ablation.csv.

    python experiments/11_phase2_plots.py
-> results/figures/onepager_ablation.png, p2_weighted_rrf.png, p2_size_depth.png
"""

from __future__ import annotations

import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from paperscout.config import RESULTS_DIR

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
FIG = RESULTS_DIR / "figures"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True})


def load(name):
    with open(RESULTS_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def val_err(row, m):
    lo, hi = json.loads(row[f"{m}_ci"])
    v = float(row[m])
    return v, (v - lo, hi - v)


def main() -> None:
    p2 = {r["config"]: r for r in load("phase2_ablations.csv")}
    p1 = {(r["chunking"], r["retriever"], r["reranker"]): r for r in load("retrieval_ablation.csv")}
    sec = lambda ret, rr="none": p1[("section", ret, rr)]  # noqa: E731

    # 1) one-pager ablation: key configurations, R@5 and MRR@10 side by side
    cfgs = [("BM25", sec("bm25")), ("BM25 + headers", p2["headers-bm25"]),
            ("Dense MiniLM", sec("dense-minilm")), ("Dense BGE", sec("dense-bge")),
            ("RRF BM25+BGE, w=1", p2["wrrf-bge-w1"]), ("RRF BM25+BGE, w=3", p2["wrrf-bge-w3"]),
            ("BM25 + CE", sec("bm25", "ce")), ("Hybrid MiniLM + CE", sec("hybrid-minilm", "ce"))]
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    y = np.arange(len(cfgs))
    for j, (m, color, lab) in enumerate((("recall@5", BLUE, "Recall@5"), ("mrr@10", ORANGE, "MRR@10"))):
        vals, errs = zip(*(val_err(r, m) for _, r in cfgs))
        off = (j - 0.5) * 0.4
        ax.barh(y + off, vals, height=0.36, color=color, label=lab, xerr=np.array(errs).T,
                error_kw={"ecolor": MUTED, "elinewidth": 0.8, "capsize": 1.5})
        for yi, v, e in zip(y + off, vals, errs):
            ax.text(v + e[1] + 0.01, yi, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, [c for c, _ in cfgs], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "onepager_ablation.png", dpi=220)
    plt.close(fig)

    # 2) weighted RRF: R@5 vs BM25 weight, one line per dense encoder (BM25 alone as reference)
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    for enc, color, lab in (("minilm", BLUE, "BM25 + MiniLM"), ("bge", ORANGE, "BM25 + BGE")):
        vals, errs = zip(*(val_err(p2[f"wrrf-{enc}-w{w}"], "recall@5") for w in (1, 2, 3)))
        ax.errorbar([1, 2, 3], vals, yerr=np.array(errs).T, color=color, marker="o", markersize=5,
                    linewidth=2, capsize=3, label=lab)
    ax.axhline(float(sec("bm25")["recall@5"]), color=MUTED, linestyle="--", linewidth=1)
    ax.text(3.05, float(sec("bm25")["recall@5"]), "BM25 alone", va="center", fontsize=8, color=MUTED)
    ax.set_xticks([1, 2, 3])
    ax.set_xlim(0.8, 3.6)
    ax.set_xlabel("BM25 weight w in weighted RRF (dense weight 1)")
    ax.set_ylabel("Recall@5")
    ax.set_title("Weighted RRF: trusting BM25 more", loc="left", color=INK, fontsize=10, pad=18)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "p2_weighted_rrf.png", dpi=170)
    plt.close(fig)

    # 3) chunk size (left) and rerank depth (right): two panels, one shared metric (R@5)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ret, color, lab in (("bm25", BLUE, "BM25"), ("dense-minilm", ORANGE, "Dense MiniLM")):
        vals, errs = zip(*(val_err(p2[f"size{s}-{ret}"], "recall@5") for s in (100, 200, 400)))
        a1.errorbar([100, 200, 400], vals, yerr=np.array(errs).T, color=color, marker="o", markersize=5,
                    linewidth=2, capsize=3, label=lab)
    a1.set_xticks([100, 200, 400])
    a1.set_xlabel("chunk size (words, section chunking)")
    a1.set_ylabel("Recall@k")
    a1.legend(frameon=False, fontsize=8)
    a1.set_title("Chunk size", loc="left", color=INK, fontsize=10)
    for m, color, lab in (("recall@5", BLUE, "Recall@5"), ("recall@1", ORANGE, "Recall@1")):
        vals, errs = zip(*(val_err(p2[f"bm25-ce-depth{d}"], m) for d in (20, 50, 100)))
        a2.errorbar([20, 50, 100], vals, yerr=np.array(errs).T, color=color, marker="o", markersize=5,
                    linewidth=2, capsize=3, label=lab)
    a2.set_xticks([20, 50, 100])
    a2.set_xlabel("rerank depth (BM25 candidates)")
    a2.legend(frameon=False, fontsize=8)
    a2.set_title("Cross-encoder depth", loc="left", color=INK, fontsize=10)
    a1.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIG / "p2_size_depth.png", dpi=170)
    plt.close(fig)
    print("phase-2 figures written")


if __name__ == "__main__":
    main()
