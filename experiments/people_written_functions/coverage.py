"""Which functions of a practice file can the search say as one step, or as an assembly of a few? No model is trained. Exploratory.

usage: coverage.py OPERATIONS_FILE [DRAWS]      (never point it at a batch that is not open)
"""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import compose_program as old
import generate_programs as g
import list_edits
import recover_lists as search
from prepare import load

ops = load(sys.argv[1])
draws, rng = int(sys.argv[2]) if len(sys.argv) > 2 else 1, np.random.default_rng(5)
x = g.inputs(400, rng)
targets = [(kind, op, ops.apply(op, x.copy(), x.copy())) for kind in ops.KINDS for op in {tuple(ops.draw(kind, rng)): 0 for _ in range(draws)}]
xt = torch.from_numpy(x.astype(np.int8)).to(old.D)
y = torch.from_numpy(np.stack([t[2] for t in targets]).astype(np.int8)).to(old.D)
said = {}
few = slice(0, 40)
with torch.no_grad():
    parts = list_edits.Assembler(xt[few], y[:, few])
    streams = [(old.steps(xt[None, few])[0], lambda i: ("step", old.STEPS[i])), (old.merges(xt[None, few], xt[few])[0], lambda i: ("merge", old.MERGES[i])), *()]
    for t, name in streams:
        for i, j in (t[:, None] == y[:, few]).flatten(2).all(2).nonzero().tolist():
            said.setdefault(j, name(i))
    for t, name in [streams[0]]:
        parts.feed(t, name)
    for t, name in search.unlisted(xt[few]):
        parts.feed(t, name)
    for j in range(len(targets)):
        whole = [list_edits.as_expression(f(i)) for f, i in parts.places[j].get(255, [])]
        for e in whole + parts.joined(j):
            if j not in said and (search.run([("expression", e)], xt) == y[j]).all():
                said[j] = e if e in whole else ("joined", len(list_edits.ex.rules(e, "a", "b")), e[0])
for j, (kind, op, _) in enumerate(targets):
    print("yes" if j in said else "NO ", *op, "|", ops.KINDS[kind][:200], "|", str(said.get(j, ""))[:90])
kinds = {t[0] for t in targets}
print(f"kinds fully covered {sum(all(j in said for j, t in enumerate(targets) if t[0] == k) for k in kinds)} of {len(kinds)}; draws covered {len(said)} of {len(targets)}")
