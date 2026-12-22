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
import expressions as ex
import list_edits
import list_programs
import recover_list_programs as search
from recover_lists import run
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
            if j not in said and (run([("expression", e)], xt) == y[j]).all():
                said[j] = e if e in whole else ("joined", len(list_edits.ex.rules(e, "a", "b")), e[0])
    # what is still missing: repairs of a simple view, then an edit followed by one more step
    left_over = [j for j in range(len(targets)) if j not in said]
    repairs = {j: list_programs.Repairs(xt[:32], y[j, :32]) for j in left_over}
    for t, name in search.unlisted(xt[:32]) if left_over else ():
        for r in repairs.values():
            r.feed(t, name)
    for j, r in repairs.items():
        for e in r.joined((xt, y[j])):
            if j not in said and (run([("expression", e)], xt) == y[j]).all():
                said[j] = ("repair", e[1])
    del repairs
    mark = torch.randint(-2 ** 62, 2 ** 62, (40 * old.N,), device=old.D)
    for edit, left in list_programs.EDITS:
        left_over = [j for j in left_over if j not in said]
        if not left_over:
            break
        want, tried = (y[left_over][:, few].flatten(1) * mark).sum(1), {}
        for t, name, count in search.after_edit(edit, left, xt[few]):
            for b in range(0, len(t), 100000):
                u = t[b:b + 100000]
                for short, v in ((False, u), (True, torch.where(list_programs.P < count, u, 0))) if left else ((False, u),):
                    h = (v.flatten(1).long() * mark).sum(1)
                    for m, i in (h == want[:, None]).nonzero()[:200].tolist():
                        if left_over[m] not in said and tried.setdefault(m, 0) < 20:
                            tried[m] += 1
                            e = name(b + i)
                            e = search.cut(e, left) if short else e
                            if (run([("expression", e)], xt) == y[left_over[m]]).all():
                                said[left_over[m]] = ("then", str(edit)[:60], len(ex.rules(e, "a", "b")))
for j, (kind, op, _) in enumerate(targets):
    print("yes" if j in said else "NO ", *op, "|", ops.KINDS[kind][:200], "|", str(said.get(j, ""))[:90])
kinds = {t[0] for t in targets}
print(f"kinds fully covered {sum(all(j in said for j, t in enumerate(targets) if t[0] == k) for k in kinds)} of {len(kinds)}; draws covered {len(said)} of {len(targets)}")
