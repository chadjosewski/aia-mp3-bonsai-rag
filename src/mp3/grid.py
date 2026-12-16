"""The grid search: chunking configs x embedding models x retrieval methods, each scored on its own
configuration's synthetic QA set, plus a with/without reranking comparison on the best configuration.

Every step writes its output under runs/<run_id>/ and reuses it on the next call, so a run can be
stopped and resumed, and evaluation code can change without re-calling any API.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from . import chunking as chunking_mod
from .chunking import chunk_document, chunk_stats
from .config import Settings
from .embeddings import EmbeddingCache, Embedder
from .metrics import evaluate
from .parse import parse_pdf
from .qa import MIN_QA, QAGenerator, relevant_sets, validate_qa_set
from .rerank import Reranker
from .retrieval import BM25Retriever, HybridRetriever, VectorRetriever
from .schemas import (BestConfiguration, Chunk, ChunkingConfig, ExperimentResult, Metrics, QASet,
                      RunManifest, dump_jsonl, load_jsonl)

console = Console()
TARGETS = {"mrr": 0.85, "recall@5": 0.90, "map": 0.80, "ndcg@5": 0.85}


def save_text(path: Path, text: str) -> None:
    """Write UTF-8 atomically: a crash mid-write never leaves a truncated file behind."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def read_qa(path: Path) -> QASet | None:
    """A saved QA set, or None if the file is unreadable (treated like an incomplete set)."""
    try:
        return QASet.model_validate_json(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def short_model(model: str) -> str:
    return model.replace("text-embedding-", "embed-")


# ----------------------------------------------------------------------------- step 1: chunks
def prepare_chunks(s: Settings, run_dir: Path) -> tuple[str, dict[str, tuple[ChunkingConfig, list[Chunk]]]]:
    chunking_mod.set_token_counter(s.token_counter)
    doc, pages = parse_pdf(s.pdf, s.parser)
    out = run_dir / "chunks"
    out.mkdir(parents=True, exist_ok=True)
    sets, stats, cache = {}, {}, {}
    for cfg in s.chunking:
        path = out / f"{cfg.name}.jsonl"
        chunks = chunk_document(doc, pages, cfg, cache, s.sentence_engine)
        if path.exists():  # chunk ids are deterministic; a changed file means the inputs changed
            old = [c.id for c in load_jsonl(path, Chunk)]
            if old != [c.id for c in chunks]:
                raise SystemExit(f"{path} differs from a fresh chunking: the PDF, parser or settings changed. "
                                 "Start a new run id.")
        else:
            dump_jsonl(path, chunks)
        sets[cfg.name] = (cfg, chunks)
        stats[cfg.name] = chunk_stats(chunks, doc)
    (run_dir / "chunk_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return doc, sets


def show_chunk_stats(run_dir: Path) -> None:
    stats = json.loads((run_dir / "chunk_stats.json").read_text(encoding="utf-8"))
    t = Table(title="Step 1: chunking")
    for col in ("Config", "Chunks", "Avg chars", "Min", "Max", "Mid-word splits", "Ends at sentence"):
        t.add_column(col, justify="right" if col != "Config" else "left")
    for name, st in stats.items():
        t.add_row(name, str(st["total_chunks"]), f"{st['avg_chars']:.0f}", str(st["min_chars"]),
                  str(st["max_chars"]), str(st["mid_word_splits"]), f"{st['share_ending_at_sentence']:.0%}")
    console.print(t)


# ----------------------------------------------------------------------------- step 2: QA
def generate_qa(s: Settings, run_dir: Path, sets, generator: QAGenerator) -> dict[str, QASet]:
    out = run_dir / "qa"
    out.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "qa_dropped.log"
    qa_sets = {}
    for name, (cfg, chunks) in sets.items():
        path = out / f"{name}.json"
        if path.exists():
            qa = read_qa(path)
            if qa is None or len(qa.items) < MIN_QA:  # incomplete or unreadable: set aside, regenerate
                aside = path.with_suffix(".incomplete.json")
                aside.unlink(missing_ok=True)
                path.rename(aside)
                found = "was unreadable" if qa is None else f"had {len(qa.items)} questions"
                console.print(f"[yellow]{name}: saved set {found}; moved to {aside.name}, regenerating[/yellow]")
        if not path.exists():
            with open(log_path, "a", encoding="utf-8") as log:
                qa = generator.generate_set(cfg, chunks, s.qa.per_config, s.qa.min_chunk_chars, s.qa.seed,
                                            log=lambda m: log.write(m + "\n"))
            if len(qa.items) < MIN_QA:
                raise SystemExit(f"{name}: only {len(qa.items)} valid questions (the brief needs {MIN_QA}); "
                                 f"not saved. Drop reasons: {qa.dropped}. Details in {log_path}.")
            save_text(path, qa.model_dump_json(indent=2))
        problems = validate_qa_set(qa, chunks)
        if problems:
            raise SystemExit(f"QA set for {name} is not aligned with its chunks: {problems[:3]}")
        console.print(f"{name}: {len(qa.items)} questions; dropped {qa.dropped or 'none'}")
        qa_sets[name] = qa
    return qa_sets


def load_qa(run_dir: Path, sets) -> dict[str, QASet]:
    out = {}
    for n in sets:
        path = run_dir / "qa" / f"{n}.json"
        if not path.exists():
            raise SystemExit(f"No question set for {n}: run `mp3 qa --run {run_dir.name}` first.")
        qa = read_qa(path)
        if qa is None or len(qa.items) < MIN_QA:
            raise SystemExit(f"{n} has {0 if qa is None else len(qa.items)} usable questions (needs {MIN_QA}): "
                             f"run `mp3 qa --run {run_dir.name}` again; it regenerates incomplete sets.")
        out[n] = qa
    return out


# ----------------------------------------------------------------------------- step 3/4: grid
def _rank(retriever, questions, qvecs, depth):
    rankings, times = [], []
    for i, q in enumerate(questions):
        t0 = time.perf_counter()
        hits = retriever.search(q, depth, None if qvecs is None else qvecs[i])
        times.append(time.perf_counter() - t0)
        rankings.append([cid for cid, _ in hits])
    return rankings, float(np.mean(times))


def _result(exp_id, emb_model, cfg, retriever, rankings, relevant, single, ks, avg_time, rule,
            **extra) -> ExperimentResult:
    m = evaluate(zip(rankings, relevant), ks, alternatives=rule == "evidence_match")
    m1 = evaluate(zip(rankings, single), ks)
    return ExperimentResult(
        experiment_id=exp_id, embedding_model=emb_model, chunking_method=cfg.name, chunker=cfg.chunker,
        retrieval_method=retriever.name, retrieval_kind=retriever.kind, ground_truth=rule,
        metrics=Metrics(**m, avg_retrieval_time=avg_time),
        metrics_single_chunk=Metrics(**m1, avg_retrieval_time=avg_time), **extra)


def run_grid(s: Settings, run_dir: Path, sets, qa_sets: dict[str, QASet], embedders: list[Embedder]):
    cache = EmbeddingCache(s.cache_dir)
    ks = s.retrieval.k_values
    depth = max(ks)
    results: list[ExperimentResult] = []
    usage = {}
    multi_counts: dict[str, int] = {}
    for name, (cfg, chunks) in sets.items():
        qa = qa_sets[name]
        questions = [it.question for it in qa.items]
        rule = s.qa.relevance
        relevant = relevant_sets(qa, chunks, rule)
        single = relevant_sets(qa, chunks, "single_chunk")
        multi_counts[name] = sum(1 for r in relevant if len(r) > 1)
        bm25 = BM25Retriever(chunks)
        rk, t = _rank(bm25, questions, None, depth)
        results.append(_result(f"bm25_{cfg.short}", None, cfg, bm25, rk, relevant, single, ks, t, rule))
        for emb in embedders:
            cvecs, new_c = cache.embed(emb, [c.text for c in chunks])
            qvecs, new_q = cache.embed(emb, questions)
            usage[emb.model] = usage.get(emb.model, 0) + new_c + new_q
            vec = VectorRetriever(chunks, cvecs, emb.model)
            hyb = HybridRetriever(bm25, vec, s.retrieval.hybrid_alpha)
            m = short_model(emb.model)
            for r, label in ((vec, "vector"), (hyb, "hybrid")):
                rk, t = _rank(r, questions, qvecs, depth)
                results.append(_result(f"{m}_{cfg.short}_{label}", emb.model, cfg, r, rk, relevant, single, ks, t,
                                       rule, hybrid_alpha=s.retrieval.hybrid_alpha if label == "hybrid" else None))
    res_dir = run_dir / "results"
    res_dir.mkdir(exist_ok=True)
    (res_dir / "experiments.json").write_text(
        json.dumps([r.model_dump() for r in results], indent=2), encoding="utf-8")
    save_text(res_dir / "ground_truth.json", json.dumps(
        {"rule": s.qa.relevance, "questions_with_more_than_one_relevant_chunk": multi_counts}, indent=2))
    best = best_configuration(results)
    (res_dir / "best_config.json").write_text(best.model_dump_json(indent=2), encoding="utf-8")
    hist_path = res_dir / "embedding_calls.json"
    history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
    if isinstance(history, dict):  # the format before 2026-12-16 held only the last call
        history = []
    history.append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "new_texts_embedded": usage})
    save_text(hist_path, json.dumps(history, indent=2))
    return results, best


def meets_targets(m: Metrics) -> dict[str, bool]:
    return {"mrr": m.mrr >= TARGETS["mrr"], "recall@5": m.recall_at_k["5"] >= TARGETS["recall@5"],
            "map": m.map_score >= TARGETS["map"], "ndcg@5": m.ndcg_at_k["5"] >= TARGETS["ndcg@5"]}


def best_configuration(results: list[ExperimentResult]) -> BestConfiguration:
    best = max(results, key=lambda r: (r.metrics.mrr, r.metrics.recall_at_k["5"]))
    return BestConfiguration(metric="mrr", experiment_id=best.experiment_id, score=best.metrics.mrr,
                             meets_targets=meets_targets(best.metrics))


def show_results(results: list[ExperimentResult], best: BestConfiguration, title="RAG Evaluation Results"):
    t = Table(title=title)
    for col in ("Experiment", "Recall@5", "Precision@5", "MRR", "MAP", "NDCG@5", "MRR (1 chunk)", "Avg Time (s)"):
        t.add_column(col, justify="left" if col == "Experiment" else "right")
    for r in sorted(results, key=lambda r: -r.metrics.mrr):
        m = r.metrics
        one = f"{r.metrics_single_chunk.mrr:.3f}" if r.metrics_single_chunk else "-"
        style = "bold green" if r.experiment_id == best.experiment_id else None
        t.add_row(r.experiment_id, f"{m.recall_at_k['5']:.3f}", f"{m.precision_at_k['5']:.3f}", f"{m.mrr:.3f}",
                  f"{m.map_score:.3f}", f"{m.ndcg_at_k['5']:.3f}", one, f"{m.avg_retrieval_time:.4f}", style=style)
    console.print(t)
    if results and results[0].ground_truth != "single_chunk":
        console.print(f"Scored with ground truth '{results[0].ground_truth}' (D-PLAN.108); "
                      "'MRR (1 chunk)' scores the same rankings with the source chunk only.")
    console.print(f"Best configuration by MRR: {best.experiment_id}  score {best.score:.3f}")
    console.print(f"Targets met: {best.meets_targets}  |  Total experiments: {len(results)}")


# ----------------------------------------------------------------------------- step 5: rerank
def rerank_best(s: Settings, run_dir: Path, sets, qa_sets, embedders: list[Embedder], reranker: Reranker,
                results: list[ExperimentResult]) -> dict:
    """Rerank the first-stage top-N of the best configuration; report metrics with and without."""
    best = max(results, key=lambda r: (r.metrics.mrr, r.metrics.recall_at_k["5"]))
    cfg, chunks = sets[best.chunking_method]
    text = {c.id: c.text for c in chunks}
    qa = qa_sets[best.chunking_method]
    questions = [it.question for it in qa.items]
    relevant = relevant_sets(qa, chunks, s.qa.relevance)
    single = relevant_sets(qa, chunks, "single_chunk")
    ks, n = s.retrieval.k_values, s.rerank.top_n
    bm25 = BM25Retriever(chunks)
    qvecs = None
    if best.retrieval_kind == "bm25":
        first = bm25
    else:
        emb = next(e for e in embedders if e.model == best.embedding_model)
        cache = EmbeddingCache(s.cache_dir)
        cvecs, _ = cache.embed(emb, [c.text for c in chunks])
        qvecs, _ = cache.embed(emb, questions)
        vec = VectorRetriever(chunks, cvecs, emb.model)
        first = vec if best.retrieval_kind == "vector" else HybridRetriever(bm25, vec, s.retrieval.hybrid_alpha)
    before, after, t_rerank = [], [], []
    for i, q in enumerate(questions):
        hits = first.search(q, n, None if qvecs is None else qvecs[i])
        before.append([cid for cid, _ in hits])
        t0 = time.perf_counter()
        reranked = reranker.rerank(q, [(cid, text[cid]) for cid, _ in hits])
        t_rerank.append(time.perf_counter() - t0)
        after.append([cid for cid, _ in reranked])
    alt = s.qa.relevance == "evidence_match"
    m_before = evaluate(zip(before, relevant), ks, alternatives=alt)
    m_after = evaluate(zip(after, relevant), ks, alternatives=alt)
    delta = {
        "mrr": m_after["mrr"] - m_before["mrr"],
        "map": m_after["map_score"] - m_before["map_score"],
        **{f"recall@{k}": m_after["recall_at_k"][str(k)] - m_before["recall_at_k"][str(k)] for k in ks},
    }
    out = {"experiment_id": best.experiment_id, "reranker": reranker.name, "first_stage_top_n": n,
           "ground_truth": s.qa.relevance, "without": m_before, "with": m_after, "delta": delta,
           "single_chunk": {"without": evaluate(zip(before, single), ks), "with": evaluate(zip(after, single), ks)},
           "avg_rerank_time_s": float(np.mean(t_rerank))}
    (run_dir / "results" / "rerank.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    t = Table(title=f"Reranking on {best.experiment_id} ({reranker.name}, top {n})")
    for col in ("", "MRR", "MAP", "Recall@1", "Recall@5", "NDCG@5"):
        t.add_column(col, justify="right")
    for label, m in (("without", m_before), ("with", m_after)):
        t.add_row(label, f"{m['mrr']:.3f}", f"{m['map_score']:.3f}", f"{m['recall_at_k']['1']:.3f}",
                  f"{m['recall_at_k']['5']:.3f}", f"{m['ndcg_at_k']['5']:.3f}")
    console.print(t)
    return out


# ----------------------------------------------------------------------------- manifest
def write_manifest(s: Settings, run_dir: Path, run_id: str, notes: str = "") -> RunManifest:
    path = run_dir / "manifest.json"
    man = RunManifest(
        run_id=run_id, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        pdf_sha256=sha256_file(s.pdf), parser=s.parser, qa_model=s.llm.model,
        qa_prompt_version=s.qa.prompt_version, qa_sampler="per_stratum_v2", embedding_models=s.embedding.models,
        chunking_configs=[c.name for c in s.chunking], hybrid_alpha=s.retrieval.hybrid_alpha,
        k_values=s.retrieval.k_values,
        notes=notes or f"sentence_engine={s.sentence_engine}; token_counter={s.token_counter}",
    )
    if path.exists():
        old = RunManifest.model_validate_json(path.read_text(encoding="utf-8"))
        same = old.model_dump(exclude={"created", "notes"}) == man.model_dump(exclude={"created", "notes"})
        if not same:
            diff = {k for k, v in man.model_dump(exclude={"created", "notes"}).items() if old.model_dump().get(k) != v}
            raise SystemExit(f"{run_id} was started with different settings ({', '.join(sorted(diff))}); "
                             "use a new run id.")
        return old
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(man.model_dump_json(indent=2), encoding="utf-8")
    return man
