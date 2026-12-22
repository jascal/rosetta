"""Store one judged round and print its verdict. usage: record_round.py SEALED_FILE ROUND RUN_DIR RESULT.json..."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

out = Path(__file__).resolve().parents[2] / "reference/benchmarks/unlisted_operations" / f"round{sys.argv[2]}"
spec = importlib.util.spec_from_file_location("sealed_operations", sys.argv[1])
sealed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sealed)
run, results = Path(sys.argv[3]), {}
for f in sys.argv[4:]:
    new = json.loads(Path(f).read_text())
    assert not set(new) & set(results), "a model was judged twice"
    results |= new
results = dict(sorted(results.items()))
groups = {g: {k: r for k, r in results.items() if k.startswith(g)} for g in ("host", "control")}
assert all(len(g) == 30 for g in groups.values()), {k: len(g) for k, g in groups.items()}
summary = {}
for g, rs in groups.items():
    kept = [r for r in rs.values() if r["verdict"] != "left out"]
    summary[g] = {"left_out": 30 - len(kept), "remaining": len(kept), "recovered": sum(r["verdict"] == "recovered" for r in kept)}
h, c = summary["host"], summary["control"]
ok = h["recovered"] >= .7 * h["remaining"] and c["recovered"] <= .05 * c["remaining"]
summary["verdict"] = "untestable" if h["remaining"] < 20 else "success" if ok else "fail"
out.mkdir(parents=True, exist_ok=True)
programs, accuracy = (json.loads((run / f).read_text()) for f in ("programs.json", "hosts.json"))
kinds = {k: sealed.KINDS[k] for k in sealed.BATCHES[int(sys.argv[2]) - 1]}
(out / "results.json").write_text(json.dumps({"summary": summary, "operations": kinds, "programs": programs, "accuracy": accuracy, "results": results}, separators=(",", ":")) + "\n")
z = [np.load(run / f"host{i:02d}.npz") for i in range(30)]
np.savez_compressed(out / "answers.npz", x=z[0]["x"], answers=np.stack([q["answer"] for q in z]))
print(json.dumps(summary))
