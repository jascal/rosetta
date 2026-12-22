"""Which operations of a judged round had also been written for a practice set? Compares outputs, not descriptions.

usage: practice_overlap.py SEALED_FILE ROUND      Uses only the operations stored in the round's published results.
"""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sealed, rng = load(sys.argv[1], "sealed"), np.random.default_rng(0)
programs = json.loads((here.parents[1] / f"reference/benchmarks/unlisted_operations/round{sys.argv[2]}/results.json").read_text())["programs"]
ops = sorted({tuple(op) for p in programs for op in p if str(op[0]).startswith("sealed")}, key=str)
x = rng.integers(0, 10, (3000, 8))
practice = []
for i in range(1, 5):
    m = load(here / f"practice/set{i}.py", f"set{i}")
    seen = {m.draw(k, rng) for k in m.KINDS for _ in range(60)}
    practice += [(f"set {i}", op, np.asarray(m.apply(op, x.copy(), x.copy()))) for op in sorted(seen, key=str)]
for op in ops:
    y = np.asarray(sealed.apply(op, x.copy(), x.copy()))
    share = [(float((z == y).mean()), s, o) for s, o, z in practice]
    same = [(s, o) for v, s, o in share if v == 1]
    print(op, "| same as", same if same else "none; closest %.2f %s %s" % max(share, key=lambda q: q[0]))
