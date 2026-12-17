"""The search guide's improvement loop over the grid (course, Unit 13: "Build and measure a search system").

1. The grid (every chunking x embedding x retrieval setup) is scored on the TUNE half only.
2. Starting from the best grid setup of the brief's four chunkers, one change at a time is tried on
   the tune half and kept by the guide's rule: Recall@5 goes up, or stays the same and MRR goes up.
   Changes, in the guide's order: structure-aware chunking, a context line, RRF fusion, a reranker.
3. The final setup is run on the HELD-OUT half once; that row is the one reported. A second held-out
   run is refused unless forced, and a forced run is recorded.

Every setup's per-question top 20 is saved, and every score is also given per slice
(chapters / Reference) and with one relevant chunk (the source) beside the evidence-match score.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from .embeddings import EmbeddingCache
from .metrics import evaluate
from .qa import relevant_sets
from .retrieval import BM25Retriever, HybridRetriever, VectorRetriever, index_text
from .schemas import ExperimentResult, Metrics, QASet

console = Console()
TARGETS = {"mrr": 0.85, "recall@5": 0.90, "map": 0.80, "ndcg@5": 0.85}
BRIEF_CHUNKERS = ("fixed_size", "sentence", "semantic")


class Setup(BaseModel):
    chunking: str
    embedding_model: str | None = None  # None for BM25 alone
    method: str  # bm25 | vector | hybrid
    fusion: str = "minmax"  # hybrid only: minmax | rrf
    alpha: float = 0.7
    context_line: bool = False
    reranker: str | None = None
    top_n: int = 20

    @property
    def id(self) -> str:
        cfg = self.chunking.replace("pymupdf_", "").replace("pdfplumber_", "")
        parts = [cfg, self.method]
        if self.embedding_model:
            parts.insert(0, self.embedding_model.replace("text-embedding-", "embed-"))
        if self.method == "hybrid":
            parts.append("rrf" if self.fusion == "rrf" else f"a{self.alpha:g}")
        if self.context_line:
            parts.append("ctx")
        if self.reranker:
            parts.append("rerank-" + self.reranker.split("/")[-1])
        return "_".join(parts)


class Scored(BaseModel):
    setup: Setup
    half: str
    metrics: Metrics  # ground truth per settings (evidence_match: alternatives)
    metrics_single_chunk: Metrics
    slices: dict[str, dict[str, float]]  # part -> {"n", "recall@5", "mrr"}


KEEP_RULES = {
    "brief_mrr": "MRR up, with Recall@5 at or above the brief's 0.90 (tune half)",
    "guide_recall": "Recall@5 up, or Recall@5 equal and MRR up (tune half; the course search guide)",
}


def better(a: Metrics, b: Metrics, rule: str = "guide_recall") -> bool:
    """Does a beat b under the keep rule?

    guide_recall: Recall@5 higher, or equal with a higher MRR (the search guide's rule).
    brief_mrr: the brief's primary metric. A setup must reach Recall@5 >= 0.90 to count; among those,
    higher MRR wins, and equal MRR falls back to higher Recall@5 (D-PLAN.110).
    """
    ra, rb = round(a.recall_at_k["5"], 6), round(b.recall_at_k["5"], 6)
    if rule == "guide_recall":
        return ra > rb or (ra == rb and a.mrr > b.mrr + 1e-9)
    if rule != "brief_mrr":
        raise ValueError(rule)
    floor = TARGETS["recall@5"]
    va, vb = ra >= floor - 1e-9, rb >= floor - 1e-9
    if va != vb:
        return va
    if not va:  # neither reaches the floor: closer to it wins
        return ra > rb or (ra == rb and a.mrr > b.mrr + 1e-9)
    return a.mrr > b.mrr + 1e-9 or (abs(a.mrr - b.mrr) <= 1e-9 and ra > rb)


def meets_targets(m: Metrics) -> dict[str, bool]:
    return {"mrr": m.mrr >= TARGETS["mrr"], "recall@5": m.recall_at_k["5"] >= TARGETS["recall@5"],
            "map": m.map_score >= TARGETS["map"], "ndcg@5": m.ndcg_at_k["5"] >= TARGETS["ndcg@5"]}


class Context:
    """Everything a setup needs, with indexes and models built once and reused."""

    def __init__(self, settings, run_dir: Path, sets, qa_sets: dict[str, QASet], embedders, rerankers=None):
        self.s, self.run_dir, self.sets, self.qa = settings, Path(run_dir), sets, qa_sets
        self.embedders = {e.model: e for e in embedders}
        self.rerankers = rerankers or {}  # name -> Reranker (built lazily by the caller)
        self.cache = EmbeddingCache(settings.cache_dir)
        self._bm25, self._vec = {}, {}
        self.labels = {}  # chunking -> {question: {"verdicts": {chunk_id: yes|partly|no}, ...}}
        for name in sets:
            path = self.run_dir / "labels" / settings.judge.prompt_version / f"{name}.json"
            if path.exists():
                self.labels[name] = json.loads(path.read_text(encoding="utf-8"))

    def rank(self, st: Setup, idx: list[int], depth: int | None = None) -> tuple[list[list[str]], list[float]]:
        """Rankings (chunk ids, best first) for the questions at positions idx, and time per query."""
        _, chunks = self.sets[st.chunking]
        qa = self.qa[st.chunking]
        items = [qa.items[i] for i in idx]
        qvecs = None
        if st.embedding_model:
            allv, _ = self.cache.embed(self.embedders[st.embedding_model], [it.question for it in qa.items])
            qvecs = allv[idx]
        r = self.retriever(st)
        depth = depth or max(self.s.retrieval.k_values + [st.top_n])
        text = {c.id: c.text for c in chunks}
        rankings, times = [], []
        for j, it in enumerate(items):
            t0 = time.perf_counter()
            hits = r.search(it.question, depth if not st.reranker else st.top_n, None if qvecs is None else qvecs[j])
            if st.reranker:
                hits = self.rerankers[st.reranker].rerank(it.question, [(cid, text[cid]) for cid, _ in hits])
            times.append(time.perf_counter() - t0)
            rankings.append([cid for cid, _ in hits])
        return rankings, times

    def questions(self, chunking: str, half: str):
        items = self.qa[chunking].items
        keep = [i for i, it in enumerate(items) if half == "all" or it.metadata.get("half") == half]
        if not keep:
            raise SystemExit(f"{chunking}: no questions in half '{half}' (QA sets before run-003 have no halves)")
        return keep

    def bm25(self, chunking: str, ctx: bool) -> BM25Retriever:
        key = (chunking, ctx)
        if key not in self._bm25:
            chunks = self.sets[chunking][1]
            self._bm25[key] = BM25Retriever(chunks, [index_text(c, ctx) for c in chunks])
        return self._bm25[key]

    def vector(self, chunking: str, model: str, ctx: bool) -> VectorRetriever:
        key = (chunking, model, ctx)
        if key not in self._vec:
            chunks = self.sets[chunking][1]
            vecs, _ = self.cache.embed(self.embedders[model], [index_text(c, ctx) for c in chunks])
            self._vec[key] = VectorRetriever(chunks, vecs, model)
        return self._vec[key]

    def retriever(self, st: Setup):
        bm = self.bm25(st.chunking, st.context_line)
        if st.method == "bm25":
            return bm
        vec = self.vector(st.chunking, st.embedding_model, st.context_line)
        if st.method == "vector":
            return vec
        return HybridRetriever(bm, vec, st.alpha, st.fusion)

    def score(self, st: Setup, half: str, save: bool = True) -> Scored:
        cfg, chunks = self.sets[st.chunking]
        qa = self.qa[st.chunking]
        idx = self.questions(st.chunking, half)
        items = [qa.items[i] for i in idx]
        rule = self.s.qa.relevance
        rel_all = relevant_sets(qa, chunks, rule, self.labels.get(st.chunking))
        one_all = relevant_sets(qa, chunks, "single_chunk")
        relevant, single = [rel_all[i] for i in idx], [one_all[i] for i in idx]
        rankings, times = self.rank(st, idx)
        ks = self.s.retrieval.k_values
        alt = rule in ("evidence_match", "judged")
        m = Metrics(**evaluate(zip(rankings, relevant), ks, alternatives=alt), avg_retrieval_time=float(np.mean(times)))
        m1 = Metrics(**evaluate(zip(rankings, single), ks), avg_retrieval_time=float(np.mean(times)))
        slices = {}
        for part in sorted({it.metadata.get("part", "") for it in items}):
            sel = [k for k, it in enumerate(items) if it.metadata.get("part", "") == part]
            e = evaluate(((rankings[k], relevant[k]) for k in sel), [5], alternatives=alt)
            slices[part or "unknown"] = {"n": len(sel), "recall@5": e["recall_at_k"]["5"], "mrr": e["mrr"]}
        if save:
            out = self.run_dir / "rankings" / half
            out.mkdir(parents=True, exist_ok=True)
            rows = [{"question": it.question, "stratum": it.metadata.get("stratum"), "part": it.metadata.get("part"),
                     "relevant": sorted(relevant[k]), "source": items[k].relevant_chunk_ids[0],
                     "top": rankings[k][:20]} for k, it in enumerate(items)]
            (out / f"{st.id}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        return Scored(setup=st, half=half, metrics=m, metrics_single_chunk=m1, slices=slices)


# ----------------------------------------------------------------------------- the grid
def grid_setups(s, sets, models: list[str]) -> list[Setup]:
    out = []
    for name, (cfg, _) in sets.items():
        out.append(Setup(chunking=name, method="bm25"))
        for model in models:
            out.append(Setup(chunking=name, embedding_model=model, method="vector"))
            out.append(Setup(chunking=name, embedding_model=model, method="hybrid", alpha=s.retrieval.hybrid_alpha))
    return out


def to_result(sc: Scored, sets) -> ExperimentResult:
    st = sc.setup
    cfg = sets[st.chunking][0]
    return ExperimentResult(
        experiment_id=st.id, embedding_model=st.embedding_model, chunking_method=st.chunking, chunker=cfg.chunker,
        retrieval_method=st.method if st.method == "bm25" else f"{st.method}_{st.embedding_model}",
        retrieval_kind=st.method, use_reranking=bool(st.reranker), reranker=st.reranker,
        hybrid_alpha=st.alpha if st.method == "hybrid" and st.fusion == "minmax" else None,
        metrics=sc.metrics, metrics_single_chunk=sc.metrics_single_chunk)


def run_grid(ctx: Context, half: str = "tune") -> list[Scored]:
    scored = [ctx.score(st, half) for st in grid_setups(ctx.s, ctx.sets, list(ctx.embedders))]
    res = ctx.run_dir / "results"
    res.mkdir(parents=True, exist_ok=True)
    results = []
    for sc in scored:
        r = to_result(sc, ctx.sets)
        r.ground_truth = f"{ctx.s.qa.relevance}; {half} half"
        results.append(r.model_dump())
    (res / f"experiments_{half}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (res / "experiments.json").write_text(json.dumps(results, indent=2), encoding="utf-8")  # for the charts
    (res / f"grid_{half}_slices.json").write_text(
        json.dumps({sc.setup.id: sc.slices for sc in scored}, indent=2), encoding="utf-8")
    show(scored, f"Grid, {half} half ({ctx.s.qa.relevance})")
    return scored


def show(scored: list[Scored], title: str, decisions: dict[str, str] | None = None) -> None:
    t = Table(title=title)
    cols = ["Setup", "Recall@5", "Prec@5", "MRR", "MAP", "NDCG@5", "MRR 1-chunk", "Ref R@5", "ms"]
    if decisions:
        cols.append("Decision")
    for c in cols:
        t.add_column(c, justify="left" if c in ("Setup", "Decision") else "right")
    for sc in scored:
        m = sc.metrics
        row = [sc.setup.id, f"{m.recall_at_k['5']:.3f}", f"{m.precision_at_k['5']:.3f}", f"{m.mrr:.3f}",
               f"{m.map_score:.3f}", f"{m.ndcg_at_k['5']:.3f}", f"{sc.metrics_single_chunk.mrr:.3f}",
               f"{sc.slices.get('reference', {}).get('recall@5', float('nan')):.3f}",
               f"{m.avg_retrieval_time * 1000:.1f}"]
        if decisions:
            row.append(decisions.get(sc.setup.id, ""))
        t.add_row(*row)
    console.print(t)


# ----------------------------------------------------------------------------- the loop
def improve(ctx: Context, grid: list[Scored], reranker_models: list[str]) -> dict:
    """One change at a time on the tune half, from the best grid setup of the brief's chunkers."""
    sets = ctx.sets
    rule = ctx.s.retrieval.keep_rule
    res = ctx.run_dir / "results"
    old = res / "report_card.json"
    if old.exists():  # a card made under another rule is kept as a record, never overwritten
        prev = json.loads(old.read_text(encoding="utf-8"))
        prev_rule = prev.get("keep_rule_id", "guide_recall")
        if prev_rule != rule:
            old.replace(res / f"report_card_{prev_rule}.json")
    brief = [sc for sc in grid if sets[sc.setup.chunking][0].chunker in BRIEF_CHUNKERS]
    best = brief[0]
    for sc in brief[1:]:
        if better(sc.metrics, best.metrics, rule):
            best = sc
    card = [{"step": "1 Grid best (brief's chunkers)", "setup": best.setup.model_dump(), "id": best.setup.id,
             "tune": best.metrics.model_dump(), "tune_single_chunk": best.metrics_single_chunk.model_dump(),
             "slices": best.slices, "decision": "baseline"}]
    current = best

    def trial(label: str, cand: Scored, note: str = "") -> None:
        nonlocal current
        keep = better(cand.metrics, current.metrics, rule)
        moved = round(abs(cand.metrics.mrr - current.metrics.mrr) * len(ctx.questions(cand.setup.chunking, "tune")), 1)
        card.append({"step": label, "setup": cand.setup.model_dump(), "id": cand.setup.id,
                     "tune": cand.metrics.model_dump(), "tune_single_chunk": cand.metrics_single_chunk.model_dump(),
                     "slices": cand.slices, "decision": "kept" if keep else "dropped",
                     "note": note or (f"MRR change equals about {moved} question(s) at rank 1" if moved < 1.5 else "")})
        if keep:
            current = cand

    # Change 1: structure-aware chunking (the best grid row with the structured chunker)
    structured = [sc for sc in grid if sets[sc.setup.chunking][0].chunker == "structured"]
    if structured:
        cand = structured[0]
        for sc in structured[1:]:
            if better(sc.metrics, cand.metrics, rule):
                cand = sc
        trial("2 Structure-aware chunking", cand)
    # Change 2: context line
    trial("3 Context line", ctx.score(current.setup.model_copy(update={"context_line": True}), "tune"))
    # Change 3: hybrid with RRF (from the current setup's chunking, embedding and context line)
    if current.setup.embedding_model:
        st = current.setup.model_copy(update={"method": "hybrid", "fusion": "rrf"})
        if st.id != current.setup.id:
            trial("4 Hybrid, reciprocal rank fusion", ctx.score(st, "tune"))
    # Change 4+: rerankers on the current top 20, one at a time
    for k, model in enumerate(reranker_models):
        trial(f"{5 + k} Reranker {model.split('/')[-1]}", ctx.score(current.setup.model_copy(
            update={"reranker": model, "top_n": 20}), "tune"))
    result = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rule": ctx.s.qa.relevance,
              "keep_rule": KEEP_RULES[rule], "keep_rule_id": rule,
              "card": card, "final": current.setup.model_dump(), "final_id": current.setup.id}
    path = ctx.run_dir / "results" / "report_card.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    t = Table(title=f"Report card, tune half (one change at a time; keep rule: {KEEP_RULES[rule]})")
    for c in ("Step", "Setup", "Recall@5", "MRR", "NDCG@5", "MRR 1-chunk", "Decision"):
        t.add_column(c)
    for row in card:
        m = row["tune"]
        t.add_row(row["step"], row["id"], f"{m['recall_at_k']['5']:.3f}", f"{m['mrr']:.3f}",
                  f"{m['ndcg_at_k']['5']:.3f}", f"{row['tune_single_chunk']['mrr']:.3f}", row["decision"])
    console.print(t)
    console.print(f"Final setup: {current.setup.id}")
    return result


def write_best_config(res: Path, heldout_out: dict) -> Path:
    """The brief's separate best-configuration summary, from the reported (held-out) row."""
    from .schemas import BestConfiguration

    m = heldout_out["heldout"]
    best = BestConfiguration(metric="mrr (held-out half)", experiment_id=heldout_out["final"], score=m["mrr"],
                             meets_targets=heldout_out["meets_targets"])
    path = res / "best_config.json"
    path.write_text(best.model_dump_json(indent=2), encoding="utf-8")
    return path


def heldout(ctx: Context, force: bool = False) -> dict:
    """Score the final setup on the held-out half, once; also every card setup on all questions."""
    res = ctx.run_dir / "results"
    card = json.loads((res / "report_card.json").read_text(encoding="utf-8"))
    lock = res / "heldout.json"
    if lock.exists() and not force:
        raise SystemExit("The held-out half was already run for this report card (results/heldout.json). "
                         "Running it again tunes on it; use --force only if you mean that, and it is recorded.")
    final = Setup(**card["final"])
    h = ctx.score(final, "heldout")
    all_rows = [{"id": row["id"], "all": ctx.score(Setup(**row["setup"]), "all", save=False).metrics.model_dump()}
                for row in card["card"]]
    previous = json.loads(lock.read_text(encoding="utf-8")) if lock.exists() else None
    out = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "final": final.id,
           "heldout": h.metrics.model_dump(), "heldout_single_chunk": h.metrics_single_chunk.model_dump(),
           "slices": h.slices, "meets_targets": meets_targets(h.metrics), "all_questions": all_rows,
           "forced_rerun": bool(previous), "previous_runs": ([previous] + previous.get("previous_runs", []))
           if previous else []}
    lock.write_text(json.dumps(out, indent=2), encoding="utf-8")
    write_best_config(res, out)
    m = h.metrics
    console.print(f"[bold]Held-out half, {final.id}[/bold]: Recall@5 {m.recall_at_k['5']:.3f}  MRR {m.mrr:.3f}  "
                  f"MAP {m.map_score:.3f}  NDCG@5 {m.ndcg_at_k['5']:.3f}  (MRR 1-chunk "
                  f"{h.metrics_single_chunk.mrr:.3f})")
    console.print(f"Targets met: {out['meets_targets']}   slices: {h.slices}")
    return out
