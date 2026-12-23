"""Store the judged searches and print the verdict of docs/internal-states-criteria.md. usage: record_results.py RUN_DIR

RUN_DIR holds primary/ and placeable/ (models) and results/SET_VERSION_NAME.json (one judged search each).
"""
import json
from pathlib import Path
import sys

import numpy as np

run, out = Path(sys.argv[1]), Path(__file__).resolve().parents[2] / "reference/benchmarks/internal_states"
VERSIONS = ("own", "other", "none", "answers")
names = [f"host{i:02d}" for i in range(30)]
results = {s: {v: {n: json.loads((run / f"results/{s}_{v}_{n}.json").read_text())[n] for n in names} for v in VERSIONS} for s in ("primary", "placeable")}
results["controls"] = {"own": {n: json.loads((run / f"results/controls_own_{n}.json").read_text())[n] for n in [n.replace("host", "control") for n in names]}}
count = {s: {v: sum(r["verdict"] == "recovered" for r in rs.values()) for v, rs in vs.items()} for s, vs in results.items()}
accuracy = {s: json.loads((run / s / "hosts.json").read_text()) for s in ("primary", "placeable")}
learned = {s: sum(a["accuracy"] >= .999 for a in accuracy[s].values()) for s in accuracy}
p = count["primary"]
a, b, c = p["own"] >= 12, p["own"] - max(p["other"], p["none"]) >= 7, count["controls"]["own"] <= 1
verdict = "too few models learned their program" if learned["primary"] < 25 else "states help" if a and b and c else "the search helps, the states do not" if a and c else "fail"
summary = {"verdict": verdict, "recovered_of_30": count, "learned": learned, "conditions": {"a": a, "b": b, "c": c},
           "shown_beyond_the_answers": p["own"] - p["answers"] >= 7}
out.mkdir(parents=True, exist_ok=True)
programs = {s: json.loads((run / s / "programs.json").read_text()) for s in accuracy}
(out / "results.json").write_text(json.dumps({"summary": summary, "programs": programs, "accuracy": accuracy, "results": results}, separators=(",", ":")) + "\n")
keep = {}
for s in accuracy:
    z = [np.load(run / s / f"{n}.npz") for n in names]
    keep |= {f"{s}_x": z[0]["x"], f"{s}_answers": np.stack([q["answer"] for q in z])}
keep["control_answers"] = np.stack([np.load(run / "primary" / f"control{i:02d}.npz")["answer"] for i in range(30)])
np.savez_compressed(out / "answers.npz", **keep)
print(json.dumps(summary, indent=1))
