"""Figures for the README / report from results/*.csv|json.

    python experiments/07_plots.py  -> results/figures/*.png
"""

from __future__ import annotations

import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from paperscout.config import RESULTS_DIR

BLUE, ORANGE = "#2a78d6", "#eb6834"  # first two categorical slots of the dataviz default palette
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
FIG = RESULTS_DIR / "figures"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True})


def load_rows():
    with open(RESULTS_DIR / "retrieval_ablation.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ci(row, metric):
    lo, hi = json.loads(row[f"{metric}_ci"])
    v = float(row[metric])
    return v - lo, hi - v


def grouped_bars(ax, labels, series, metric):
    """Horizontal grouped bars, one group per label, with bootstrap-CI whiskers."""
    y = np.arange(len(labels))
    h = 0.36
    for j, (name, color, rows) in enumerate(series):
        vals = [float(r[metric]) for r in rows]
        err = np.array([ci(r, metric) for r in rows]).T
        off = (j - 0.5) * (h + 0.04)
        ax.barh(y + off, vals, height=h, color=color, label=name, xerr=err,
                error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2})
        for yi, v, hi in zip(y + off, vals, err[1]):
            ax.text(v + hi + 0.012, yi, f"{v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    pick = lambda **kw: next(r for r in rows if all(r[k] == v for k, v in kw.items()))  # noqa: E731

    # 1) retriever x reranker on section chunking
    retrievers = ["bm25", "dense-minilm", "dense-bge", "hybrid-minilm", "hybrid-bge"]
    for metric, title in (("recall@5", "Recall@5"), ("mrr@10", "MRR@10")):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        grouped_bars(ax, retrievers, [
            ("first stage only", BLUE, [pick(chunking="section", retriever=r, reranker="none") for r in retrievers]),
            ("+ cross-encoder rerank", ORANGE, [pick(chunking="section", retriever=r, reranker="ce") for r in retrievers]),
        ], metric)
        ax.set_xlabel(f"{title} (95% bootstrap CI, n = 103 questions)")
        ax.set_title(f"{title} by retriever - section chunking", loc="left", color=INK, fontsize=11, pad=22)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"retrievers_{metric.replace('@', '_at_')}.png", dpi=160)
        plt.close(fig)

    # 2) chunking strategy, for BM25 and the best hybrid pipeline
    strategies = ["fixed", "recursive", "section"]
    fig, ax = plt.subplots(figsize=(7, 3.0))
    grouped_bars(ax, strategies, [
        ("BM25", BLUE, [pick(chunking=s, retriever="bm25", reranker="none") for s in strategies]),
        ("hybrid (MiniLM) + rerank", ORANGE, [pick(chunking=s, retriever="hybrid-minilm", reranker="ce") for s in strategies]),
    ], "recall@5")
    ax.set_xlabel("Recall@5 (95% bootstrap CI)")
    ax.set_title("Recall@5 by chunking strategy", loc="left", color=INK, fontsize=11, pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "chunking_recall_at_5.png", dpi=160)
    plt.close(fig)

    # 3) latency per stage (section chunking), single series
    lat = json.loads((RESULTS_DIR / "retrieval_latency.json").read_text("utf-8"))["section"]
    stages = [s for s in ("bm25", "dense_minilm", "dense_bge", "rrf", "rerank_50") if s in lat]
    vals = [lat[s]["median_ms"] for s in stages]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.barh(stages, vals, color=BLUE, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v * 1.15, i, f"{v:.1f} ms", va="center", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("median latency per query (ms, log scale; 2 CPU threads)")
    ax.set_title("Where query time goes", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "latency_per_stage.png", dpi=160)
    plt.close(fig)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
