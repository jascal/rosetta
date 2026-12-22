"""Store one judged round and print its verdict. usage: record_round.py FUNCTIONS_FILE ROUND RUN_DIR KNOWN_JSON RESULT.json...

ROUND "repeat" is the declared repeat on batch 4: no controls and no verdict."""
import json
from pathlib import Path
import sys

import numpy as np

from prepare import load

out = Path(__file__).resolve().parents[2] / "reference/benchmarks/people_written_functions" / (f"round{sys.argv[2]}" if sys.argv[2] != "repeat" else "repeat")
functions, run, known, results = load(sys.argv[1]), Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text()), {}
for f in sys.argv[5:]:
    new = json.loads(Path(f).read_text())
    assert not set(new) & set(results), "a model was judged twice"
    results |= new
results = dict(sorted(results.items()))
hosts, controls = ({k: r for k, r in results.items() if k.startswith(g)} for g in ("host", "control"))
assert (len(hosts), len(controls)) == (40, 0 if sys.argv[2] == "repeat" else 30)


def count(rs):
    kept = [r for r in rs if r["verdict"] != "left out"]
    return {"left_out": len(rs) - len(kept), "remaining": len(kept), "recovered": sum(r["verdict"] == "recovered" for r in kept)}


summary = {"models": count(list(hosts.values())), "not_known_before": count([r for k, r in hosts.items() if not known[k]]),
           "known_before": count([r for k, r in hosts.items() if known[k]]), "controls": count(list(controls.values()))}
m, n, c = summary["models"], summary["not_known_before"], summary["controls"]
enough = m["remaining"] >= 20 and n["remaining"] >= 15
ok = m["recovered"] >= .7 * m["remaining"] and n["recovered"] >= .7 * n["remaining"] and c["recovered"] <= .05 * 30
summary["verdict"] = "none (repeat)" if sys.argv[2] == "repeat" else "untestable" if not enough else "success" if ok else "fail"
programs, accuracy = (json.loads((run / f).read_text()) for f in ("programs.json", "hosts.json"))
names = [p[0][1] for p in programs]
out.mkdir(parents=True, exist_ok=True)
(out / "results.json").write_text(json.dumps({"summary": summary, "functions": {k: functions.FUNCTIONS[k] for k in names}, "programs": names, "accuracy": accuracy, "results": results}, separators=(",", ":")) + "\n")
z = [np.load(run / f"host{i:02d}.npz") for i in range(40)]
np.savez_compressed(out / "answers.npz", x=z[0]["x"], answers=np.stack([q["answer"] for q in z]))
print(json.dumps(summary))
