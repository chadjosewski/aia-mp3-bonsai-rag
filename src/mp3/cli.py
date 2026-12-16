"""Command line: mp3 <step> --run <run_id>. Each step reuses what earlier steps saved."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .config import Settings, load_settings, require_env


def _run_dir(s: Settings, run_id: str) -> Path:
    if not re.fullmatch(r"run-\d{3}[a-z0-9-]*", run_id):
        raise SystemExit("run ids look like run-001 (optionally run-001-note)")
    return s.runs_dir / run_id


def _embedders(s: Settings):
    from .embeddings import OpenAIEmbedder

    key = require_env(s.embedding.api_key_env)
    e = s.embedding
    return [OpenAIEmbedder(m, key, e.base_url, e.batch_size, e.workers, e.max_retries, e.timeout_s) for m in e.models]


def _generator(s: Settings):
    from .qa import QAGenerator

    if not s.llm.model:
        raise SystemExit("Set [llm] model in config.toml (no default QA model is assumed).")
    return QAGenerator(s.llm.model, require_env(s.llm.api_key_env), s.llm.base_url, s.qa.prompt_version,
                       s.llm.temperature, s.llm.max_retries, s.llm.timeout_s, s.qa.workers)


def _reranker(s: Settings):
    from .rerank import CohereReranker, CrossEncoderReranker

    if s.rerank.kind == "cohere":
        return CohereReranker(require_env(s.rerank.api_key_env), s.rerank.model)
    return CrossEncoderReranker(s.rerank.model)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="mp3")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-pdf", help="render the curated book sections into data/bonsai-book-v1.4.pdf")
    b.add_argument("--sections", nargs="+", default=["data/curation-bonsai-book-v1.4/sections.jsonl",
                                                     "data/curation-bonsai-book-v1.4/reference-sections.jsonl"])
    b.add_argument("--reference-from", help="a bonsai-book checkout at v1.4: re-curate the Reference first")
    b.add_argument("--notice", default="data/curation-bonsai-book-v1.4/PDF-NOTICE.md")
    c = sub.add_parser("compare-parsers", help="pdfplumber vs PyMuPDF on the PDF")
    c.add_argument("--out", default="results/parser_comparison.json")
    for name in ("chunk", "qa", "grid", "rerank", "charts", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--run", required=True)
    a = p.parse_args(argv)
    s = load_settings(a.config)

    if a.cmd == "build-pdf":
        from .buildpdf import build_pdf

        if a.reference_from:
            from .reference import curate_reference, write_sections

            write_sections(curate_reference(Path(a.reference_from), "v1.4", "910f455"), Path(a.sections[-1]))
        print(build_pdf([Path(x) for x in a.sections], Path(a.notice), s.pdf))
        return
    if a.cmd == "compare-parsers":
        from .parse import compare_parsers

        files = ["data/curation-bonsai-book-v1.4/sections.jsonl", "data/curation-bonsai-book-v1.4/reference-sections.jsonl"]
        ref = "\n".join(json.loads(line)["text"] for f in files for line in open(f, encoding="utf-8"))
        ref = re.sub(r"[*`|#>!-]", " ", ref)
        rows = compare_parsers(s.pdf, ref)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        for r in rows:
            print(r)
        return

    from . import grid

    run_dir = _run_dir(s, a.run)
    grid.write_manifest(s, run_dir, a.run)
    _, sets = grid.prepare_chunks(s, run_dir)
    if a.cmd in ("chunk", "all"):
        grid.show_chunk_stats(run_dir)
    if a.cmd in ("qa", "all"):
        grid.generate_qa(s, run_dir, sets, _generator(s))
    if a.cmd in ("grid", "rerank", "all"):
        qa_sets = grid.load_qa(run_dir, sets)
        embedders = _embedders(s)
        results, best = grid.run_grid(s, run_dir, sets, qa_sets, embedders)
        grid.show_results(results, best)
        if a.cmd in ("rerank", "all"):
            grid.rerank_best(s, run_dir, sets, qa_sets, embedders, _reranker(s), results)
    if a.cmd in ("charts", "all"):
        from .charts import make_all

        for path in make_all(run_dir, Path("visualizations")):
            print(path)


if __name__ == "__main__":
    main()
