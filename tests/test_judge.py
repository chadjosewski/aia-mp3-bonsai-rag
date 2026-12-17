import csv
import json

import pytest

from mp3 import grid
from mp3.config import Settings
from mp3.embeddings import HashEmbedder
from mp3.judge import Judge, build_pools, summary
from mp3.loop import Context, grid_setups
from mp3.qa import relevant_sets
from mp3.schemas import ChunkingConfig
from mp3.spotcheck import score_sheet, write_sheet

from .test_pipeline import StubGenerator, small_pdf  # noqa: F401


class StubJudge(Judge):
    """No LLM: a candidate is 'yes' if it shares the source's first four words, else 'no'."""

    def __init__(self):
        self.model, self.prompt_version, self.workers, self.seed = "stub", "judge_stub", 2, 1
        self.calls = 0

    def judge_one(self, question, answer, candidates):
        self.calls += 1
        src_words = set(answer.split())
        return {cid: ("yes" if src_words and src_words <= set(t.split()) else "no") for cid, t in candidates}


def _setup(tmp_path, pdf):
    s = Settings(pdf=pdf, parser="pymupdf", token_counter="approx", runs_dir=tmp_path / "runs",
                 cache_dir=tmp_path / "cache",
                 chunking=[ChunkingConfig(parser="pymupdf", chunker="fixed_size", chunk_size=64, overlap=10)])
    s.qa.per_config, s.qa.min_chunk_chars = 20, 10
    run_dir = s.runs_dir / "run-004"
    grid.write_manifest(s, run_dir, "run-004")
    _, sets = grid.prepare_chunks(s, run_dir)
    qa = grid.generate_qa(s, run_dir, sets, StubGenerator())
    for name in qa:  # the stub's reference answer: the chunk's first four words
        for it in qa[name].items:
            it.metadata["answer"] = it.metadata["evidence"]
    ctx = Context(s, run_dir, sets, qa, [HashEmbedder(model="hash-a")])
    return s, run_dir, sets, qa, ctx


def test_pools_labels_ground_truth_and_spotcheck(tmp_path, small_pdf):  # noqa: F811
    s, run_dir, sets, qa, ctx = _setup(tmp_path, small_pdf)
    pools = build_pools(ctx, grid_setups(s, sets, ["hash-a"]), depth=5)
    name = next(iter(sets))
    assert set(pools[name]) == {str(i) for i in range(len(qa[name].items))}
    src = {str(i): it.relevant_chunk_ids[0] for i, it in enumerate(qa[name].items)}
    assert all(src[k] not in c and len(c) <= 15 for k, c in pools[name].items())  # 3 setups x depth 5

    judge = StubJudge()
    ldir = run_dir / "labels" / "judge_stub"
    path = ldir / f"{name}.json"
    labels = judge.label_config(name, qa[name], sets[name][1], pools[name], path)
    assert judge.calls == 20 and all(v["source_verdict"] == "yes" for v in labels.values())
    again = judge.label_config(name, qa[name], sets[name][1], pools[name], path)  # resumable: no new calls
    assert judge.calls == 20 and again == labels
    assert summary(labels)["questions"] == 20

    with pytest.raises(SystemExit, match="needs labels"):
        relevant_sets(qa[name], sets[name][1], "judged")
    judged = relevant_sets(qa[name], sets[name][1], "judged", labels)
    exact = relevant_sets(qa[name], sets[name][1], "evidence_match")
    assert all(e <= j for e, j in zip(exact, judged))

    sheet = write_sheet(ldir, sets, qa, 6, seed=1)
    rows = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
    assert rows and "judge" not in rows[0] and all(r["your_verdict"] == "" for r in rows)
    key = json.loads((ldir / "spotcheck_key.json").read_text(encoding="utf-8"))
    assert all(key[r["id"]]["judge"] in ("yes", "partly", "no") for r in rows)
    for r in rows:  # agree with the judge on every pair
        r["your_verdict"] = key[r["id"]]["judge"]
    filled = run_dir / "filled.csv"
    with open(filled, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert score_sheet(ldir, filled)["agreement"] == 1.0
    # a second sheet (another judge version) leaves out every pair already checked
    ldir2 = run_dir / "labels" / "judge_stub2"
    ldir2.mkdir()
    (ldir2 / f"{name}.json").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    write_sheet(ldir2, sets, qa, 6, seed=1, exclude_dirs=[ldir])
    key2 = json.loads((ldir2 / "spotcheck_key.json").read_text(encoding="utf-8"))
    first = {(r["question"], r["chunk_id"]) for r in key.values()}
    assert not first & {(r["question"], r["chunk_id"]) for r in key2.values()}
