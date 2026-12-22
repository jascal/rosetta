"""Recover programs whose operations are on nobody's list. Protocol: docs/unlisted-operations-protocol.md.

usage: recover_unlisted.py OUT.json HOST.npz...        (torch; GPU used if present)
First the old search (compose_program). If it fails, chains that contain one general step (general_steps): select positions by a
condition, then order and pick, or summarise. Sees only inputs and the model's answers.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

import compose_program as old
from general_steps import D, N, STEPS, V, WINDOWS, general, general_declarations, general_rules

WINDOW_LIST, PER_WINDOW = list(WINDOWS), len(STEPS) // len(WINDOWS)
SIZE = len(old.STEPS) + len(old.MERGES)


def run(chain, x):
    """Apply a chain to [n, position]; -1 marks a value its table does not know."""
    s = x
    for link in chain:
        if link[0] == "general":
            i = STEPS.index(link[1])
            w = i // PER_WINDOW
            t = torch.cat([general(b, slice(w, w + 1))[i % PER_WINDOW] for b in s.split(500)])
            s = torch.where((s < 0).any(1, keepdim=True), -1, t) if (s < 0).any() else t
        elif link[0] == "table":
            s = old.run([link], s)
        else:
            s = merged(link, s, x) if link[0] == "merge" else old.run([link], s.clamp_min(0)).where(~(s < 0).any(1, keepdim=True), -1)
    return s


def merged(link, s, x):
    t = torch.cat([old.merges(a[None], b)[0, old.MERGES.index(link[1])] for a, b in zip(s.clamp_min(0).split(1000), x.split(1000))])
    return torch.where(s < 0, -1, t)


def fit_table(chain, merge, x, y):
    s = run(chain, x)
    return old.fit_table([], None, s, y) if merge is None else fit_before_merge(s, merge, x, y)


def fit_before_merge(s, merge, x, y):
    constant = torch.arange(V, dtype=torch.int8, device=D)[:, None, None].expand(V, *x.shape)
    good = torch.stack([(merged(("merge", merge), c, x) == y).flatten() for c in constant], 1).long()
    s = s.flatten().long()
    count = torch.zeros(V, V, dtype=torch.long, device=D).index_add_(0, s, good)
    return {v: int(count[v].argmax()) for v in torch.unique(s).tolist()}


def rules(chain):
    out, a = [], "tok"
    for i, (kind, step) in enumerate(chain, 1):
        b = f"s{i}"
        out.append((f"// step {i}: {'table of values' if kind == 'table' else step}",
                    general_rules(step, a, b) if kind == "general" else old.step_rules(kind, step, a, b, f"m{i}")))
        a = b
    return out + [("// answer", [f"cdecide(I,V) :- query(I,P), {a}(I,P,V)."])]


def clauses(chain):
    return sum(len(r) for _, r in rules(chain))


def circuit(chain):
    text = [".decl query(i:number, p:number)", ".input query", ".decl cdecide(inst:number, out:number)"]
    for i, (kind, _) in enumerate(chain, 1):
        text += general_declarations(f"s{i}") if kind == "general" else [f".decl s{i}(i:number, p:number, v:number)"]
        text += [f".decl m{i}(v:number, w:number)"] if kind == "table" else []
    for note, r in rules(chain):
        text += [note, *r]
    return "\n".join(text) + "\n"


class Best:
    """The best chain so far, judged on all learning sequences: agreement first, then fewest clauses."""

    def __init__(self, x, y, chain, agree):
        self.x, self.y, self.chain, self.agree, self.tried = x, y, chain, agree, set()

    def offer(self, chain):
        key = repr(chain)
        if key in self.tried:
            return
        self.tried.add(key)
        agree, cost = float((run(chain, self.x) == self.y).float().mean()), clauses(chain)
        if agree > self.agree + .0005 or (agree > self.agree - .0005 and cost < clauses(self.chain)):
            self.chain, self.agree = chain, agree

    def offer_with_table(self, chain, merge=None):
        chain = chain + [("table", fit_table(chain, merge, self.x, self.y))]
        self.offer(chain if merge is None else chain + [("merge", merge)])

    def simplify(self):
        before = None
        while before != self.chain:
            before = self.chain
            for i in range(len(before)):
                if len(before) > 1:
                    self.offer(before[:i] + before[i + 1:])

    @property
    def done(self):
        return self.agree >= 1 - old.MAX_ERROR


def sample(x, y):
    """12 varied sequences, then 52 more: the screening sets."""
    varied = torch.stack([(y == v).any(1) for v in range(V)]).sum(0) * 10 + torch.stack([(x == v).any(1) for v in range(V)]).sum(0)
    order = torch.argsort(varied, descending=True, stable=True)
    few = order[:old.FEW * 20:20]
    return torch.cat([few, order[torch.linspace(old.FEW * 20, len(order) - 1, old.MIDDLE - old.FEW, device=D).long()]])


def lowest(found, limit):
    """found: list of (misses, code) tensors -> codes of the lowest, and their misses."""
    misses, code = (torch.cat(c) for c in zip(*found))
    k = torch.argsort(misses, stable=True)[:limit]
    return code[k], misses[k]


def search_general(x, y, best):
    """Chains with one general step, alone, after an old step or before one, each with an optional final table or table and merge."""
    some = sample(x, y)
    xm, ym = x[some], y[some]
    few, yf = slice(0, old.FEW), y[some[:old.FEW]]
    _, seen = old.unique(xm[None], torch.zeros(0, dtype=torch.long, device=D))
    first, _, move, _ = old.grow(xm[None], xm, seen)
    starts = [[]] + [[old.move_name(m)] for m in move.tolist()]
    bases = torch.cat([xm[None], first])
    plain, tabled = [], []                                                  # general step last
    for i, b in enumerate(bases):
        t = general(b[few])
        misses = (t != yf).flatten(1).sum(1)
        k = (misses <= 2).nonzero()[:, 0]
        plain.append((misses[k], i * len(STEPS) + k))
        misses = old.table_misses(t, yf)
        k = misses.topk(200, largest=False).indices
        tabled.append((misses[k], i * len(STEPS) + k))
    for found, table in ((plain, False), (tabled, True)):
        code, _ = lowest(found, 4000)
        if len(code):
            misses = []
            for base in torch.unique(code // len(STEPS)).tolist():
                k = (code // len(STEPS) == base).nonzero()[:, 0]
                t = general(bases[base])[code[k] % len(STEPS)]
                misses.append((old.table_misses(t, ym) if table else (t != ym).flatten(1).sum(1), code[k]))
            for c in lowest(misses, 8)[0].tolist():
                chain = starts[c // len(STEPS)] + [("general", STEPS[c % len(STEPS)])]
                best.offer_with_table(chain) if table else best.offer(chain)
    if best.done:
        return
    streams = general(xm)                                                   # general step first
    keep, _ = old.unique(streams, torch.zeros(0, dtype=torch.long, device=D))
    streams = streams[keep]
    m = old.merged_table_misses(streams, xm, ym).flatten()
    for c in m.topk(8, largest=False).indices.tolist():
        best.offer_with_table([("general", STEPS[int(keep[c // len(old.MERGES)])])], old.MERGES[c % len(old.MERGES)])
    plain, tabled = [], []
    for i in range(0, len(streams), 1000):
        s = streams[i:i + 1000, few]
        t = torch.cat([old.steps(s), old.merges(s, xm[few])], 1).flatten(0, 1)
        misses = (t != yf).flatten(1).sum(1)
        k = (misses <= 2).nonzero()[:, 0]
        plain.append((misses[k], i * SIZE + k))
        misses = old.table_misses(t, yf)
        k = misses.topk(500, largest=False).indices
        tabled.append((misses[k], i * SIZE + k))
    for found, table in ((plain, False), (tabled, True)):
        code, _ = lowest(found, 4000)
        misses = []
        for part in code.split(200):
            s = streams[part // SIZE]
            t = torch.cat([old.steps(s), old.merges(s, xm)], 1)[torch.arange(len(part), device=D), part % SIZE]
            misses.append((old.table_misses(t, ym) if table else (t != ym).flatten(1).sum(1), part))
        if misses:
            for c in lowest(misses, 8)[0].tolist():
                chain = [("general", STEPS[int(keep[c // SIZE])]), old.move_name(c % SIZE)]
                best.offer_with_table(chain) if table else best.offer(chain)


def learn(x, y):
    """(best chain, agreement on the learning sequences, whether the old search alone was enough)."""
    chain, agree = old.search(x, y)
    best = Best(x, y, chain, agree)
    if best.done:
        return chain, agree, True
    search_general(x, y, best)
    best.simplify()
    return best.chain, best.agree, False


def study(path, pool):
    begun = time.time()
    z = np.load(path)
    x, y = (torch.from_numpy(z[k]).to(D) for k in ("x", "answer"))
    learning, late = slice(0, old.LEARN), slice(old.LEARN, None)
    truth = z["answer"][late]
    single = [("table", old.fit_table([], None, x[learning], y[learning]))]
    if old.meets(old.run(single, x)[late].cpu().numpy(), truth):
        return {"verdict": "left out", "why": "token table"}
    chain, agree, known = learn(x[learning], y[learning])
    got = run(chain, x)[late].cpu().numpy()
    if known and old.meets(got, truth) and clauses(chain) <= old.MAX_CLAUSES:
        return {"verdict": "left out", "why": "old method recovers it", "chain": show(chain)}
    seconds = time.time() - begun
    counts = {"ndomain": int(truth.size), "nmiss": int(((got >= 0) & (got != truth)).sum()), "nuncov": int((got < 0).sum())}
    text, good = circuit(chain), False
    if old.meets(got, truth):                                               # the verdict comes from Datalog; clear misses are not replayed
        parts = list(pool.map(old.judge, [(text, a, b) for a, b in zip(np.array_split(z["x"][late], 24), np.array_split(truth, 24))]))
        total = {k: sum(p[k] for p in parts) for k in old.KEYS}
        assert all(total[k] == v for k, v in counts.items()) and not total["nmissing"] and not total["ninvalid"], (total, counts)
        good = clauses(chain) <= old.MAX_CLAUSES
    odd = run(chain, torch.from_numpy(z["odd_x"]).to(D)).cpu().numpy()
    return {"verdict": "recovered" if good else "missed", "clauses": clauses(chain), "coverage": 1 - counts["nuncov"] / truth.size,
            "error": counts["nmiss"] / max(1, truth.size - counts["nuncov"]), "learning_agreement": agree, "counts": counts,
            "unusual_agreement": float((odd == z["odd_answer"]).mean()), "search_seconds": round(seconds, 1), "chain": show(chain), "circuit": text}


def show(chain):
    return [[k, sorted(s.items()) if k == "table" else s] for k, s in chain]


def main():
    out, results = Path(sys.argv[1]), {}
    with ProcessPoolExecutor(min(12, os.cpu_count() or 1)) as pool, torch.no_grad():
        for path in sys.argv[2:]:
            r = results[Path(path).stem] = study(path, pool)
            shown = " > ".join("table" if k == "table" else str(s) for k, s in r.get("chain", []))
            print(Path(path).stem, r["verdict"], *(f"{k}={r[k]:.5g}" for k in ("clauses", "coverage", "error", "search_seconds") if k in r), r.get("why", ""), shown, flush=True)
            out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
