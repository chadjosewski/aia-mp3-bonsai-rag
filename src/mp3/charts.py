"""The six charts the brief requires, saved as PNG under visualizations/. Targets are drawn on each."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from .loop import TARGETS  # noqa: E402

COLORS = {"bm25": "#d08c2e", "vector": "#2e6fd0", "hybrid": "#3a9a5b"}


def _load(run_dir: Path) -> list[dict]:
    return json.loads((Path(run_dir) / "results" / "experiments.json").read_text(encoding="utf-8"))


def _short_cfg(name: str) -> str:
    for p in ("pdfplumber_", "pymupdf_"):
        name = name.replace(p, "")
    return (name.replace("fixed_size_chunk_size", "fixed_").replace("_overlap", "/")
            .replace("sentence_sent", "sent_").replace("semantic_maxtok", "semantic_"))


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def mrr_bar(rows, out):
    rows = sorted(rows, key=lambda r: -r["metrics"]["mrr"])
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(range(len(rows)), [r["metrics"]["mrr"] for r in rows],
           color=[COLORS[r["retrieval_kind"]] for r in rows])
    ax.axhline(TARGETS["mrr"], color="red", ls="--", lw=1, label=f"target MRR ≥ {TARGETS['mrr']}")
    ax.set_xticks(range(len(rows)), [r["experiment_id"] for r in rows], rotation=70, ha="right", fontsize=8)
    ax.set_ylabel("MRR")
    ax.set_ylim(0, 1)
    ax.set_title("MRR by experiment (colour = retrieval method)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    ax.legend(handles + [ax.lines[0]], list(COLORS) + [ax.lines[0].get_label()], loc="upper left",
              bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    return _save(fig, out, "01_mrr_by_experiment.png")


def recall_precision_scatter(rows, out):
    fig, ax = plt.subplots(figsize=(8, 6))
    for r in rows:
        m = r["metrics"]
        ax.scatter(m["recall_at_k"]["5"], m["precision_at_k"]["5"], color=COLORS[r["retrieval_kind"]], s=40)
    top = sorted(rows, key=lambda r: -r["metrics"]["mrr"])[:5]
    for r in top:
        m = r["metrics"]
        ax.annotate(r["experiment_id"], (m["recall_at_k"]["5"], m["precision_at_k"]["5"]), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.axvline(TARGETS["recall@5"], color="red", ls="--", lw=1, label=f"target Recall@5 ≥ {TARGETS['recall@5']}")
    ax.axhline(0.2, color="grey", ls=":", lw=1, label="Precision@5 ceiling with 1 relevant chunk = 0.20")
    ax.set_xlabel("Recall@5")
    ax.set_ylabel("Precision@5")
    ax.set_title("Recall@5 vs Precision@5 (top 5 by MRR labelled)")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, out, "02_recall_vs_precision.png")


def chunking_heatmap(rows, out):
    cfgs = sorted({r["chunking_method"] for r in rows})
    models = sorted({r["embedding_model"] for r in rows if r["embedding_model"]})
    mat = np.full((len(cfgs), len(models)), np.nan)
    for i, c in enumerate(cfgs):
        for j, m in enumerate(models):
            xs = [r["metrics"]["mrr"] for r in rows if r["chunking_method"] == c and r["embedding_model"] == m]
            mat[i, j] = np.mean(xs) if xs else np.nan
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.heatmap(mat, annot=True, fmt=".3f", cmap="viridis", vmin=0, vmax=1, ax=ax,
                xticklabels=models, yticklabels=[_short_cfg(c) for c in cfgs])
    ax.set_title(f"Mean MRR (vector and hybrid) by chunking x embedding; target {TARGETS['mrr']}")
    return _save(fig, out, "03_chunking_embedding_heatmap.png")


def retrieval_grouped(rows, out):
    cfgs = sorted({r["chunking_method"] for r in rows})
    kinds = ["bm25", "vector", "hybrid"]
    width = 0.27
    fig, ax = plt.subplots(figsize=(10, 5))
    for k_i, kind in enumerate(kinds):
        vals = []
        for c in cfgs:
            xs = [r["metrics"]["mrr"] for r in rows if r["chunking_method"] == c and r["retrieval_kind"] == kind]
            vals.append(max(xs) if xs else 0)
        ax.bar(np.arange(len(cfgs)) + (k_i - 1) * width, vals, width, label=kind, color=COLORS[kind])
    ax.axhline(TARGETS["mrr"], color="red", ls="--", lw=1, label=f"target MRR ≥ {TARGETS['mrr']}")
    ax.set_xticks(range(len(cfgs)), [_short_cfg(c) for c in cfgs])
    ax.set_ylabel("MRR (best embedding model per method)")
    ax.set_ylim(0, 1)
    ax.set_title("Retrieval method by chunking configuration")
    ax.legend()
    return _save(fig, out, "04_retrieval_methods.png")


def metric_correlation(rows, out):
    names = ["Recall@1", "Recall@5", "Recall@10", "Precision@1", "Precision@5", "MRR", "MAP", "NDCG@5", "NDCG@10"]
    data = np.array([[r["metrics"]["recall_at_k"]["1"], r["metrics"]["recall_at_k"]["5"],
                      r["metrics"]["recall_at_k"]["10"], r["metrics"]["precision_at_k"]["1"],
                      r["metrics"]["precision_at_k"]["5"], r["metrics"]["mrr"], r["metrics"]["map_score"],
                      r["metrics"]["ndcg_at_k"]["5"], r["metrics"]["ndcg_at_k"]["10"]] for r in rows])
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(data.T)  # a metric that is constant across experiments has no correlation (NaN)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax,
                xticklabels=names, yticklabels=names, mask=np.isnan(corr))
    ax.set_title("Correlation of IR metrics across experiments (blank: metric constant)")
    return _save(fig, out, "05_metric_correlation.png")


def pareto(points):
    """Indices of points not dominated (lower time and higher MRR)."""
    keep = []
    for i, (t, m) in enumerate(points):
        if not any((t2 <= t and m2 >= m) and (t2 < t or m2 > m) for j, (t2, m2) in enumerate(points) if j != i):
            keep.append(i)
    return keep


def time_vs_quality(rows, out):
    pts = [(r["metrics"]["avg_retrieval_time"] * 1000, r["metrics"]["mrr"]) for r in rows]
    front = set(pareto(pts))
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, r in enumerate(rows):
        ax.scatter(*pts[i], color=COLORS[r["retrieval_kind"]], s=60 if i in front else 25,
                   edgecolor="black" if i in front else "none")
        if i in front:
            ax.annotate(r["experiment_id"], pts[i], fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.axhline(TARGETS["mrr"], color="red", ls="--", lw=1, label=f"target MRR ≥ {TARGETS['mrr']}")
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator

    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Average retrieval time per query (ms, log scale; index search only)")
    ax.set_ylabel("MRR")
    ax.set_title("Response time vs quality (Pareto-optimal points outlined and labelled)")
    ax.legend(fontsize=8)
    return _save(fig, out, "06_time_vs_quality.png")


def make_all(run_dir: Path, out: Path) -> list[Path]:
    rows = _load(run_dir)
    return [f(rows, out) for f in (mrr_bar, recall_precision_scatter, chunking_heatmap, retrieval_grouped,
                                    metric_correlation, time_vs_quality)]
