"""Which functions of a batch equal an operation used in earlier development? Prints counts only; writes a flag per model.

Earlier means: every practice set, the opened batches 1 to 3 of the last study, and the opened batches of this one.

usage: known_before.py FUNCTIONS_FILE KEPT_JSON ROUND SEALED_OPERATIONS_FILE OUT_JSON
"""
import json
from pathlib import Path
import sys

import numpy as np

from prepare import load

functions, number, sealed = load(sys.argv[1]), int(sys.argv[3]), load(sys.argv[4])
batch = json.loads(Path(sys.argv[2]).read_text())[40 * (number - 1):40 * number]
rng = np.random.default_rng(0)
x = rng.integers(0, 10, (3000, 8))
sets = [load(Path(__file__).resolve().parents[1] / f"unlisted_operations/practice/set{i}.py") for i in range(1, 5)]
sets += [load(Path(__file__).resolve().parent / f"practice/set{i}.py") for i in (1, 2)] if number > 1 else []
draws = [(m, k) for m in sets for k in m.KINDS] + [(sealed, k) for b in sealed.BATCHES[:3] for k in b]
known = {functions.apply(name, x.copy()).astype(np.int64).tobytes() for name in json.loads(Path(sys.argv[2]).read_text())[:40 * (number - 1)]}
for m, k in draws:
    for op in {tuple(m.draw(k, rng)) for _ in range(60)}:
        known.add(np.asarray(m.apply(op, x.copy(), x.copy())).astype(np.int64).tobytes())
flags = {f"host{i:02d}": functions.apply(name, x.copy()).astype(np.int64).tobytes() in known for i, name in enumerate(batch)}
Path(sys.argv[5]).write_text(json.dumps(flags, indent=1) + "\n")
print(f"{len(known)} earlier operations; {sum(flags.values())} of {len(flags)} functions equal one of them")
