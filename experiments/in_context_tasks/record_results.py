"""Store the judged searches and print the verdict of docs/language-model-states-criteria.md. usage: record_results.py TASK_DIR RESULT_DIR"""
import json
import math
from pathlib import Path
import sys

import numpy as np

tasks, run, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(__file__).resolve().parents[2] / "reference/benchmarks/language_model_states"
COUNT, NOTICED, LEAD = 60, .002, .01
results = {v: json.loads((run / f"{v}.json").read_text()) for v in ("own", "answers", "both", "other", "none")}
names = [f"task{i:02d}" for i in range(COUNT)]
assert all(sorted(r) == names for r in results.values())


def compare(a, b):
    d = [results[a][n]["agreement"] - results[b][n]["agreement"] for n in names]
    better, worse = sum(q > NOTICED for q in d), sum(q < -NOTICED for q in d)
    n = better + worse
    p = min(1, 2 * sum(math.comb(n, k) for k in range(max(better, worse), n + 1)) / 2 ** n) if n else 1
    return {"lead": sum(d) / COUNT, "better": better, "worse": worse, "p": p, "holds": better > worse and p < .05}


pairs = {f"{a} against {b}": compare(a, b) for a, b in (("own", "answers"), ("own", "other"), ("own", "none"), ("both", "answers"))}
main = pairs["own against answers"]
verdict = "not shown" if not (main["holds"] and pairs["own against other"]["holds"]) else "states help beyond the answers" if main["lead"] >= LEAD else "a small lead"
summary = {"verdict": verdict, "mean_agreement": {v: sum(q["agreement"] for q in r.values()) / COUNT for v, r in results.items()}, "comparisons": pairs,
           "at_least_95_percent": {v: sum(q["agreement"] >= .95 for q in r.values()) for v, r in results.items()}}
out.mkdir(parents=True, exist_ok=True)
(out / "results.json").write_text(json.dumps({"summary": summary, "tasks": json.loads((tasks / "tasks.json").read_text()), "results": results}, separators=(",", ":")) + "\n")
z = [np.load(tasks / f"{n}.npz") for n in names]
np.savez_compressed(out / "answers.npz", x=z[0]["x"], answers=np.stack([q["answer"] for q in z]), confident=np.packbits(np.stack([q["confidence"] > .5 for q in z])))
print(json.dumps(summary, indent=1))
