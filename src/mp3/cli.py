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
    for name in ("chunk", "qa", "label", "spotcheck", "grid", "loop", "heldout", "charts"):
        sp = sub.add_parser(name)
        sp.add_argument("--run", required=True)
        if name == "spotcheck":
            sp.add_argument("--score", help="a filled-in spot-check CSV to score against the judge")
        if name == "heldout":
            sp.add_argument("--force", action="store_true", help="run the held-out half again (recorded)")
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
    if a.cmd == "chunk":
        grid.show_chunk_stats(run_dir)
    if a.cmd == "qa":
        grid.generate_qa(s, run_dir, sets, _generator(s))
    if a.cmd == "label":
        from .judge import Judge, build_pools, summary
        from .loop import Context, grid_setups

        qa_sets = grid.load_qa(run_dir, sets)
        ctx = Context(s, run_dir, sets, qa_sets, _embedders(s))
        pools = build_pools(ctx, grid_setups(s, sets, s.embedding.models), s.judge.pool_depth)
        ldir = run_dir / "labels" / s.judge.prompt_version
        ldir.mkdir(parents=True, exist_ok=True)
        pool_path = run_dir / "labels" / "pools.json"
        if pool_path.exists():  # the pool is fixed once; every judge version labels the same pool
            pools = json.loads(pool_path.read_text(encoding="utf-8"))
        else:
            pool_path.write_text(json.dumps(pools, indent=1), encoding="utf-8")
        judge = Judge(s.judge.model or s.llm.model, require_env(s.llm.api_key_env), s.llm.base_url,
                      s.judge.prompt_version, s.llm.max_retries, s.llm.timeout_s, s.judge.workers)
        out = {}
        with open(ldir / "judge_errors.log", "a", encoding="utf-8") as log:
            for name, (cfg, chunks) in sets.items():
                labels = judge.label_config(name, qa_sets[name], chunks, pools[name],
                                            ldir / f"{name}.json", log=lambda m: log.write(m + "\n"))
                out[name] = summary(labels)
                print(f"{name}: {out[name]}")
        (ldir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if a.cmd == "spotcheck":
        from .spotcheck import score_sheet, write_sheet

        ldir = run_dir / "labels" / s.judge.prompt_version
        if a.score:
            print(json.dumps(score_sheet(ldir, Path(a.score)), indent=2))
        else:
            print(write_sheet(ldir, sets, grid.load_qa(run_dir, sets), s.judge.spotcheck_n, s.qa.seed,
                              exclude_dirs=[d for d in (run_dir / "labels").iterdir() if d.is_dir() and d != ldir]))
    if a.cmd in ("grid", "loop", "heldout"):
        from .loop import Context, heldout, improve, run_grid

        qa_sets = grid.load_qa(run_dir, sets)
        rerankers = {}
        if a.cmd in ("loop", "heldout"):
            from .rerank import CrossEncoderReranker

            rerankers = {m: CrossEncoderReranker(m) for m in s.rerank.models}
        ctx = Context(s, run_dir, sets, qa_sets, _embedders(s), rerankers)
        if a.cmd in ("grid", "loop"):
            scored = run_grid(ctx, "tune")
        if a.cmd == "loop":
            improve(ctx, scored, s.rerank.models)
        if a.cmd == "heldout":
            heldout(ctx, force=a.force)
    if a.cmd == "charts":
        from .charts import make_all

        for path in make_all(run_dir, Path("visualizations")):
            print(path)


if __name__ == "__main__":
    main()
