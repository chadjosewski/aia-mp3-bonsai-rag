"""Pooled relevance labels by an LLM judge (D-PLAN.111; LLM-assisted labels, D-PLAN.70).

The book says many things twice: a chapter explains a panel, the Reference describes the same panel
in other words, and the operator index repeats each tooltip. A question generated from one of them
is answered by the others too, and scoring them as misses understates retrieval (run-003, iteration 7).

The candidate POOL is fixed before any decision: for every question (both halves), the chunks that
the five grid setups of its chunking configuration rank above the source chunk, or in their top
`pool_depth` when the source is lower. The judge then reads the question, the generator's reference
answer and the candidates, blind to which one is the source (it is shuffled in as a control), and
says for each whether the chunk alone answers the question: yes, partly or no. "yes" chunks join
the ground truth as alternatives. A chunk outside the pool counts as not relevant (pooling bias,
stated in the README). Chad spot-checks a sample by hand (`mp3 spotcheck`).
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .qa import FATAL_ERRORS, PROMPTS_DIR, root_cause

MAX_CHUNK_CHARS = 1500  # long chunks are cut for the judge; the cut is marked


class Verdict(BaseModel):
    candidate: str = Field(description="The candidate label, e.g. C3.")
    answers: Literal["yes", "partly", "no"] = Field(
        description="yes: this text alone gives the reference answer; partly: some of it; no: it does not.")


class JudgeOut(BaseModel):
    verdicts: list[Verdict]


def build_pools(ctx, setups, depth: int) -> dict[str, dict[str, list[str]]]:
    """chunking -> question position (as a string) -> candidate chunk ids (source excluded)."""
    pools: dict[str, dict[str, list[str]]] = {}
    for name in ctx.sets:
        qa = ctx.qa[name]
        idx = list(range(len(qa.items)))
        per_q: dict[str, set[str]] = {str(i): set() for i in idx}
        for st in [s for s in setups if s.chunking == name]:
            rankings, _ = ctx.rank(st, idx, depth=max(depth, 20))
            for i, (it, ranked) in enumerate(zip(qa.items, rankings)):
                src = it.relevant_chunk_ids[0]
                cut = ranked.index(src) if src in ranked[:depth] else depth
                per_q[str(i)] |= set(ranked[:cut])
        pools[name] = {k: sorted(c) for k, c in per_q.items()}
    return pools


class Judge:
    def __init__(self, model: str, api_key: str, base_url: str | None = None, prompt_version: str = "judge_v1",
                 max_retries: int = 3, timeout_s: float = 90.0, workers: int = 4, seed: int = 7):
        import instructor
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s)
        mode = instructor.Mode.TOOLS if base_url is None else instructor.Mode.JSON
        self.client = instructor.from_openai(client, mode=mode)
        self.model, self.prompt_version, self.max_retries, self.workers = model, prompt_version, max_retries, workers
        self.system = (PROMPTS_DIR / f"{prompt_version}.md").read_text(encoding="utf-8")
        self.seed = seed

    def judge_one(self, question: str, answer: str, candidates: list[tuple[str, str]]) -> dict[str, str]:
        """candidates: (chunk_id, text). Returns chunk_id -> yes|partly|no."""
        rng = random.Random(f"{self.seed}|{question}")
        order = candidates[:]
        rng.shuffle(order)
        labels = {f"C{i + 1}": cid for i, (cid, _) in enumerate(order)}
        blocks = []
        for i, (_, text) in enumerate(order):
            t = text if len(text) <= MAX_CHUNK_CHARS else text[:MAX_CHUNK_CHARS] + " [...]"
            blocks.append(f"[C{i + 1}]\n{t}")
        user = (f"QUESTION: {question}\nREFERENCE ANSWER: {answer}\n\nCANDIDATES:\n\n" + "\n\n".join(blocks)
                + f"\n\nGive one verdict for each of C1 to C{len(order)}.")
        out = self.client.chat.completions.create(
            model=self.model, response_model=JudgeOut, max_retries=self.max_retries,
            messages=[{"role": "system", "content": self.system}, {"role": "user", "content": user}])
        got = {v.candidate.strip().upper(): v.answers for v in out.verdicts}
        missing = [k for k in labels if k not in got]
        if missing:
            raise ValueError(f"judge skipped {missing}")
        return {labels[k]: got[k] for k in labels}

    def label_config(self, name: str, qa, chunks, pool: dict[str, list[str]], out_path: Path, log=None) -> dict:
        """Label every question of one chunking configuration; resumable (saved after each batch)."""
        text = {c.id: c.text for c in chunks}
        done = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        todo = [(str(i), it) for i, it in enumerate(qa.items) if str(i) not in done]

        def run(key_item):
            key, item = key_item
            src = item.relevant_chunk_ids[0]
            cands = [(cid, text[cid]) for cid in pool.get(key, []) if cid != src] + [(src, text[src])]
            try:
                verdicts = self.judge_one(item.question, item.metadata.get("answer", ""), cands)
                return key, item, verdicts, None
            except Exception as e:
                cause = root_cause(e)
                if type(cause).__name__ in FATAL_ERRORS:
                    raise SystemExit(f"Judging stopped: {type(cause).__name__}: {str(cause)[:300]}") from e
                return key, item, None, f"{type(e).__name__}: {str(e)[:150]}"

        if todo:  # one first, so a bad key or model stops at once
            first = [run(todo[0])]
            with ThreadPoolExecutor(max_workers=self.workers) as pool_ex:
                results = first + list(pool_ex.map(run, todo[1:]))
            for key, item, verdicts, err in results:
                if err:
                    if log:
                        log(f"[{name}] judge error on {item.question!r}: {err}")
                    continue
                src = item.relevant_chunk_ids[0]
                done[key] = {"question": item.question, "source": src, "source_verdict": verdicts.pop(src),
                                       "verdicts": verdicts, "half": item.metadata.get("half"),
                                       "judge": f"{self.model}:{self.prompt_version}"}
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(done, indent=1), encoding="utf-8")
            tmp.replace(out_path)
        missing = [i for i in range(len(qa.items)) if str(i) not in done]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} questions not labelled (errors logged); run `mp3 label` again")
        return done


def summary(labels: dict) -> dict:
    n = len(labels)
    yes = sum(1 for v in labels.values() if any(x == "yes" for x in v["verdicts"].values()))
    src_ok = sum(1 for v in labels.values() if v["source_verdict"] == "yes")
    cands = sum(len(v["verdicts"]) for v in labels.values())
    return {"questions": n, "candidates_judged": cands, "questions_with_another_yes": yes,
            "source_judged_yes": src_ok}
