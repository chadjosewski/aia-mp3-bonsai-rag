"""The grid search: chunking configs x embedding models x retrieval methods, each scored on its own
configuration's synthetic QA set, plus a with/without reranking comparison on the best configuration.

Every step writes its output under runs/<run_id>/ and reuses it on the next call, so a run can be
stopped and resumed, and evaluation code can change without re-calling any API.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.table import Table

from . import chunking as chunking_mod
from .chunking import chunk_document, chunk_stats
from .config import Settings
from .parse import find_headings, parse_pdf
from .qa import MIN_QA, QAGenerator, validate_qa_set
from .schemas import Chunk, ChunkingConfig, QASet, RunManifest, dump_jsonl, load_jsonl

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
    headings = find_headings(s.pdf, pages) if s.parser == "pymupdf" else None
    out = run_dir / "chunks"
    out.mkdir(parents=True, exist_ok=True)
    sets, stats, cache = {}, {}, {}
    for cfg in s.chunking:
        path = out / f"{cfg.name}.jsonl"
        chunks = chunk_document(doc, pages, cfg, cache, s.sentence_engine, headings)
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


# ----------------------------------------------------------------------------- manifest
def write_manifest(s: Settings, run_dir: Path, run_id: str, notes: str = "") -> RunManifest:
    path = run_dir / "manifest.json"
    man = RunManifest(
        run_id=run_id, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        pdf_sha256=sha256_file(s.pdf), parser=s.parser, qa_model=s.llm.model,
        qa_prompt_version=s.qa.prompt_version, qa_sampler="per_stratum_halves_v3", embedding_models=s.embedding.models,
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
