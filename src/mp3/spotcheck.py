"""Chad's blind spot check of the judge's labels (tune half only; D-PLAN.111).

`write_sheet` picks n judged (question, passage) pairs from the tune half, half of them judged "yes"
and half "partly" or "no", shuffled, and writes them to a CSV without the judge's verdict. Chad fills
in the `your_verdict` column (yes / partly / no). `score_sheet` compares the two: agreement on
yes-versus-not, its kappa, and the judge's hit rate on Chad's yes and not-yes pairs.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path


def write_sheet(label_dir: Path, sets, qa_sets, n: int, seed: int, exclude_dirs=()) -> Path:
    """label_dir: runs/<run>/labels/<judge version>. Pairs already on an earlier sheet are left out."""
    rng = random.Random(f"spotcheck|{seed}|{label_dir.name}")
    seen = set()
    for d in exclude_dirs:
        k = Path(d) / "spotcheck_key.json"
        if k.exists():
            seen |= {(r["config"], r["question"], r["chunk_id"]) for r in json.loads(k.read_text(encoding="utf-8")).values()}
    yes, other = [], []
    for name, (cfg, chunks) in sets.items():
        text = {c.id: c.text for c in chunks}
        labels = json.loads((label_dir / f"{name}.json").read_text(encoding="utf-8"))
        items = qa_sets[name].items
        for key, lab in labels.items():
            if lab.get("half") != "tune":
                continue
            q = lab["question"]
            for cid, v in lab["verdicts"].items():
                if (name, q, cid) in seen:
                    continue
                row = {"config": name, "question": q, "reference_answer": items[int(key)].metadata.get("answer", ""),
                       "chunk_id": cid, "passage": text[cid], "judge": v}
                (yes if v == "yes" else other).append(row)
    pick = rng.sample(yes, min(n // 2, len(yes))) + rng.sample(other, min(n - min(n // 2, len(yes)), len(other)))
    rng.shuffle(pick)
    out = label_dir / "spotcheck.csv"
    key = label_dir / "spotcheck_key.json"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "reference_answer", "passage", "your_verdict"])
        for i, r in enumerate(pick, start=1):
            w.writerow([i, r["question"], r["reference_answer"], r["passage"], ""])
    key.write_text(json.dumps({str(i): r for i, r in enumerate(pick, start=1)}, indent=1), encoding="utf-8")
    return out


def score_sheet(label_dir: Path, sheet: Path) -> dict:
    key = json.loads((label_dir / "spotcheck_key.json").read_text(encoding="utf-8"))
    with open(sheet, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    pairs = []
    for r in rows:
        mine = (r.get("your_verdict") or "").strip().lower()
        if mine not in ("yes", "partly", "no"):
            raise SystemExit(f"row {r['id']}: your_verdict must be yes, partly or no (got {mine!r})")
        pairs.append((mine == "yes", key[r["id"]]["judge"] == "yes"))
    n = len(pairs)
    agree = sum(a == b for a, b in pairs) / n
    pa_yes, pb_yes = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa_yes * pb_yes + (1 - pa_yes) * (1 - pb_yes)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
    on_yes = [b for a, b in pairs if a]
    on_no = [not b for a, b in pairs if not a]
    out = {"pairs": n, "agreement": round(agree, 3), "kappa": round(kappa, 3),
           "judge_yes_when_chad_yes": f"{sum(on_yes)}/{len(on_yes)}",
           "judge_not_yes_when_chad_not_yes": f"{sum(on_no)}/{len(on_no)}"}
    (label_dir / "spotcheck_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
