"""Which operations of a practice file can the search language say as one step? No model is trained. Exploratory.

usage: coverage.py OPERATIONS_FILE [DRAWS]      (never point it at a sealed batch)
"""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import compose_program as old
import generate_programs as g
import recover_expressions as search

spec = importlib.util.spec_from_file_location("practice_operations", sys.argv[1])
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)
draws, rng = int(sys.argv[2]) if len(sys.argv) > 2 else 4, np.random.default_rng(5)
x = g.inputs(300, rng)
targets = [(kind, op, ops.apply(op, x.copy(), x.copy())) for kind in ops.KINDS for op in {ops.draw(kind, rng): 0 for _ in range(draws)}]
xt = torch.from_numpy(x.astype(np.int8)).to(old.D)
y = torch.from_numpy(np.stack([t[2] for t in targets]).astype(np.int8)).to(old.D)
said = {}
with torch.no_grad():
    few = slice(0, 40)
    extra = [(old.steps(xt[None, few])[0], lambda i: ("step", old.STEPS[i])), (old.merges(xt[None, few], xt[few])[0], lambda i: ("merge", old.MERGES[i]))]
    r = torch.randint(-2 ** 62, 2 ** 62, (40 * 8,), device=old.D)
    want = (y[:, few].flatten(1).long() * r).sum(1)
    for t, name in [*extra, *search.unlisted(xt[few])]:
        have = torch.cat([(b.flatten(1).long() * r).sum(1) for b in t.split(20000)])
        for i in torch.isin(have, want).nonzero()[:, 0].tolist():
            for j in (want == have[i]).nonzero()[:, 0].tolist():
                if j not in said and (search.run([name(i)], xt) == y[j]).all():
                    said[j] = name(i)
for kind in ops.KINDS:
    mine = [j for j, t in enumerate(targets) if t[0] == kind]
    ok = [j for j in mine if j in said]
    print(f"{len(ok)}/{len(mine)}", kind, "|", "" if len(ok) == len(mine) else ops.KINDS[kind], "|", said[ok[0]] if ok else "", [targets[j][1][1:] for j in mine if j not in said] if ok and len(ok) < len(mine) else "")
kinds = [k for k in ops.KINDS]
full = sum(all(j in said for j, t in enumerate(targets) if t[0] == k) for k in kinds)
print(f"kinds fully covered {full} of {len(kinds)}; draws covered {len(said)} of {len(targets)}")
