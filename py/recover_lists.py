"""Recover whole functions: recover_expressions.py plus the list edits and the assembler of list_edits.py.

usage: recover_lists.py OUT.json HOST.npz...        (torch; GPU used if present)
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
import general_steps as wide
import recover_unlisted as base
import derived_steps as deep
import expressions
import list_edits
import rich_steps as rich
from recover_shortlisted import internal_order, sample

BASES = 60                                                                 # listed first steps tried, best encoded in the internal states first

N, V, D = old.N, old.V, old.D
SIZE = base.SIZE


def run(chain, x):
    s = x
    for link in chain:
        if link[0] in ("rich", "derived", "expression"):
            t = {"rich": rich, "derived": deep, "expression": expressions}[link[0]].apply(link[1], s.clamp_min(0))
            s = torch.where((s < 0).any(1, keepdim=True), -1, t)
        elif link[0] == "merge":
            s = base.merged(link, s, x)
        else:
            s = base.run([link], s)
    return s


def rules(chain):
    out, a = [], "tok"
    for i, (kind, step) in enumerate(chain, 1):
        b = f"s{i}"
        r = expressions.rules(step, a, b) if kind == "expression" else deep.step_rules(step, a, b) if kind == "derived" else rich.step_rules(step, a, b) if kind == "rich" else wide.general_rules(step, a, b) if kind == "general" else old.step_rules(kind, step, a, b, f"m{i}")
        out.append((f"// step {i}: {'table of values' if kind == 'table' else step}", r))
        a = b
    return out + [("// answer", [f"cdecide(I,V) :- query(I,P), {a}(I,P,V)."])]


def clauses(chain):
    return sum(len(r) for _, r in rules(chain))


def circuit(chain):
    text = [".decl query(i:number, p:number)", ".input query", ".decl cdecide(inst:number, out:number)"]
    for i, (kind, step) in enumerate(chain, 1):
        b = f"s{i}"
        text += expressions.declared(expressions.rules(step, f"s{i - 1}" if i > 1 else "tok", b), f"s{i - 1}" if i > 1 else "tok") if kind == "expression" else deep.program(step, f"s{i - 1}" if i > 1 else "tok", b)[0] if kind == "derived" else rich.declarations(b) if kind == "rich" else wide.general_declarations(b) if kind == "general" else [f".decl {b}(i:number, p:number, v:number)"]
        text += [f".decl m{i}(v:number, w:number)"] if kind == "table" else []
    for note, r in rules(chain):
        text += [note, *r]
    return "\n".join(text) + "\n"


class Best(base.Best):
    def offer(self, chain):
        key = repr(chain)
        if key in self.tried:
            return
        self.tried.add(key)
        agree, cost = float((run(chain, self.x) == self.y).float().mean()), clauses(chain)
        if agree > self.agree + .0005 or (agree > self.agree - .0005 and cost < clauses(self.chain)):
            self.chain, self.agree = chain, agree

    def offer_with_table(self, chain, merge=None):
        s = run(chain, self.x)
        t = old.fit_table([], None, s, self.y) if merge is None else base.fit_before_merge(s, merge, self.x, self.y)
        self.offer(chain + [("table", t)] + ([] if merge is None else [("merge", merge)]))


def unlisted(s):
    """Every rich, general and derived step and every expression on s: (streams, naming function)."""
    yield from (( t, lambda i, f=f: ("rich", f(i))) for t, f in rich.all_streams(s))
    yield wide.general(s), lambda i: ("general", wide.STEPS[i])
    yield from ((t, lambda i, f=f: ("derived", f(i))) for t, f in deep.all_streams(s))
    yield from ((t, lambda i, f=f: ("expression", f(i))) for t, f in expressions.all_streams(s))
    for t, f in list_edits.all_streams(s):
        g = lambda i, f=f: ("expression", f(i))
        g.last_only = getattr(f, "last_only", False)
        yield t, g


def search_rich_first(x, y, best, some, unlisted=unlisted, repairs=None):
    """One unlisted step, then nothing, a value table, or a listed step."""
    xm, ym = x[some[:32]], y[some[:32]]                                    # 32 sequences: millions of results must fit in memory
    seen, ends, names, exact, tabled = torch.zeros(0, dtype=torch.long, device=D), [0], [], [], []
    store = torch.empty(9_000_000, *xm.shape, dtype=torch.int8)               # in main memory; pages are only used once written
    parts = list_edits.Assembler(xm, ym[None])
    parts.feed(old.steps(xm[None])[0], lambda i: ("step", old.STEPS[i]))
    for t, name in unlisted(xm):
        parts.feed(t, name)
        if repairs is not None:
            repairs.feed(t, name)
        for part in range(0, len(t), 250000):
            u = t[part:part + 250000]
            k, seen = old.unique(u, seen)
            u = u[k]
            for kept, misses in ((exact, (u != ym).flatten(1).sum(1)), (tabled, old.table_misses(u, ym))):
                value, at = misses.topk(min(24, len(k)), largest=False)
                kept += [(v, len(kept) + n, name, int(k[a]) + part) for n, (v, a) in enumerate(zip(value.tolist(), at.tolist()))]
                kept.sort(key=lambda z: z[:2])
                del kept[24:]
            if not getattr(name, "last_only", False) and ends[-1] + len(k) <= len(store):
                store[ends[-1]:ends[-1] + len(k)] = u.cpu()
                ends.append(ends[-1] + len(k))
                names.append((name, part + k))
    streams = store[:ends[-1]]

    def named(i):
        c = int(np.searchsorted(ends, i, side="right")) - 1
        name, where = names[c]
        return name(int(where[i - ends[c]]))
    for _, _, name, i in exact:
        best.offer([name(i)])
    for e in parts.joined(check=(x[:500], y[:500])):
        best.offer([("expression", e)])
    for e in [] if repairs is None else repairs.joined(check=(x[:500], y[:500])):
        best.offer([("expression", e)])
    for _, _, name, i in tabled:
        best.offer_with_table([name(i)])
    if best.done:
        return
    few, yf, found = slice(0, old.FEW), ym[:old.FEW], []
    quick = slice(0, 4)                                                     # most pairs already fail on four sequences
    for i in range(0, len(streams), 4000):
        s = streams[i:i + 4000, few].to(D)
        t = torch.cat([old.steps(s[:, quick]), old.merges(s[:, quick], xm[quick])], 1)
        some_right = ((t != yf[quick]).flatten(2).sum(2) <= 1)
        a = some_right.any(1).nonzero()[:, 0]
        for w in a.split(1000):
            t = torch.cat([old.steps(s[w]), old.merges(s[w], xm[few])], 1)
            misses = (t != yf).flatten(2).sum(2)
            c, b = (misses <= 1).nonzero(as_tuple=True)
            found.append((misses[c, b], (i + w[c]) * SIZE + b))
    code = base.lowest(found, 1_000_000)[0].sort().values
    again, which = [], torch.unique(code // SIZE)
    for part in which.split(400):                                           # each stream once, with all of its candidate steps
        k = code[torch.isin(code // SIZE, part)]
        s = streams[part.cpu()].to(D)
        t = torch.cat([old.steps(s), old.merges(s, xm)], 1)
        misses = (t != ym).flatten(2).sum(2)[torch.searchsorted(part, k // SIZE), k % SIZE]
        again.append((misses, k))
    if again:
        for c in base.lowest(again, 12)[0].tolist():
            best.offer([named(c // SIZE), old.move_name(c % SIZE)])


def search_rich_last(x, y, best, some, host, unlisted=unlisted):
    """A listed step, then one unlisted step."""
    xm, ym = x[some], y[some]
    _, seen = old.unique(xm[None], torch.zeros(0, dtype=torch.long, device=D))
    first, _, move, _ = old.grow(xm[None], xm, seen)
    heads = [old.move_name(m) for m in move.tolist()] + [("expression", e) for e in list_edits.FIRST_EDITS]
    first = torch.cat([first, torch.stack([run([h], xm) for h in heads[len(first):]])])
    probe = torch.cat([some, torch.arange(192, device=D)])
    encoded = torch.stack([run([h], x[probe]) for h in heads])
    few, yf = slice(0, old.FEW), ym[:old.FEW]
    for tried, i in enumerate(internal_order(host, x[probe], encoded)[:BASES], 1):
        for part, target in ((few, yf), (slice(None), ym)):                 # crowded ties on 12 sequences are settled on all 64
            found, close = [], 0
            parts = list_edits.Assembler(first[i][part], target[None], cases=False)
            for t, name in unlisted(first[i][part]):
                if part is few:
                    parts.feed(t, name)
                misses = (t != target).flatten(1).sum(1)
                close += int((misses <= 1).sum())
                value, k = misses.topk(min(12, len(misses)), largest=False)
                found += [(v, name, j) for v, j in zip(value.tolist(), k.tolist())]
            if part is few:
                for e in parts.joined(limit=4, pieces=2, check=(run([heads[i]], x[:500]), y[:500])):
                    best.offer([heads[i], ("expression", e)])
            if close <= 12:
                break
        found.sort(key=lambda f: f[0])
        limit = max(1, found[0][0]) if tried <= 3 else 1                    # near misses are only worth a look for the best encoded
        for v, name, j in found[:12]:
            if v <= limit:
                best.offer([heads[i], name(j)])
        if best.done:
            return tried
    return tried


def learn(x, y, host):
    chain, agree = old.search(x, y)
    best = Best(x, y, chain, agree)
    if best.done:
        return chain, agree, True, None
    some, tried = sample(x, y), None
    search_rich_first(x, y, best, some)
    if not best.done:
        torch.cuda.empty_cache()
        tried = search_rich_last(x, y, best, some, host)
    best.simplify()
    return best.chain, best.agree, False, tried


def study(path, pool, learn=learn):
    begun = time.time()
    z = np.load(path)
    x, y = (torch.from_numpy(z[k]).to(D) for k in ("x", "answer"))
    learning, late = slice(0, old.LEARN), slice(old.LEARN, None)
    truth = z["answer"][late]
    single = [("table", old.fit_table([], None, x[learning], y[learning]))]
    if old.meets(old.run(single, x)[late].cpu().numpy(), truth):
        return {"verdict": "left out", "why": "token table"}
    chain, agree, known, tried = learn(x[learning], y[learning], path)
    got = run(chain, x)[late].cpu().numpy()
    if known and old.meets(got, truth) and clauses(chain) <= old.MAX_CLAUSES:
        return {"verdict": "left out", "why": "old method recovers it", "chain": base.show(chain)}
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
            "error": counts["nmiss"] / max(1, truth.size - counts["nuncov"]), "learning_agreement": agree, "counts": counts, "first_steps_tried": tried,
            "unusual_agreement": float((odd == z["odd_answer"]).mean()), "search_seconds": round(seconds, 1), "chain": base.show(chain), "circuit": text}


def label(path):
    return Path(path).parent.name if Path(path).stem == "host0" else Path(path).stem


def main(learn=learn):
    out, results = Path(sys.argv[1]), {}
    torch.cuda.set_per_process_memory_fraction(.46)                         # two searches share one card
    with ProcessPoolExecutor(min(5, os.cpu_count() or 1)) as pool, torch.no_grad():
        for path in sys.argv[2:]:
            r = results[label(path)] = study(path, pool, learn)
            shown = " > ".join("table" if k == "table" else str(s) for k, s in r.get("chain", []))
            print(label(path), r["verdict"], *(f"{k}={r[k]:.5g}" for k in ("clauses", "error", "search_seconds", "first_steps_tried") if r.get(k) is not None), r.get("why", ""), shown, flush=True)
            out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
