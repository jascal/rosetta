"""Recover a short chain of operations from a sequence model's behaviour, write it as Datalog and have dl/equiv.dl judge it.

usage: compose_program.py OUT.json HOST.npz...        (torch; GPU used if present)
Sees only inputs and the model's answers. Must not import generate_programs.

Language: a stream starts as the tokens. A step reads another position, aggregates over a window, sorts, merges with the token, or maps
values through a learned table. Steps are tried shortest chain first: every chain is run on a few sequences, survivors on more.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

from certificate import check

ROOT = Path(__file__).resolve().parents[1]
D = "cuda" if torch.cuda.is_available() else "cpu"
N, V, LEARN, MIDDLE, FEW = 8, 10, 4000, 64, 12
MAX_CLAUSES, MAX_ERROR, COMPLETE = 100, .001, .995
WINDOWS = [(a, b) for a in (-7, -2, -1, 0) for b in (0, 1, 2, 7) if (a, b) != (0, 0)]        # offsets; the own position is inside
KEYS = ("ndomain", "nmiss", "nuncov", "nmissing", "ninvalid")

READS = [("offset", k) for k in range(1 - N, N) if k] + [("rotate", k) for k in range(1, N)] + [("mirror", 0)] + [("fixed", k) for k in range(N)]
EXTREMES = [(e, w) for w in WINDOWS for e in ("max", "min")]
RELATED = [("count " + r, w) for r in ("equal", "smaller", "larger") for w in WINDOWS]
VALUES = [(r, c, w) for r in ("count value", "count at least") for c in range(V) for w in WINDOWS if not (r == "count at least" and c == 0)]
NEAREST = [(how + " " + r, way) for r in ("smaller", "larger") for way in ("before", "after") for how in ("closest", "farthest")]
SORTS = [("sort up", 0), ("sort down", 0)] + [("rank", k) for k in range(N)]
STEPS = READS + EXTREMES + RELATED + VALUES + NEAREST + SORTS
MERGES = [("max with token", 0), ("min with token", 0), ("sum mod", 0), ("difference", 0), ("minus token mod", 0), ("token minus mod", 0)]
MERGES += [(how, k) for k in range(1, N) for how in ("stream if position below", "token if position below")]
MERGES += [("stream if even position", 0), ("token if even position", 0)]
MERGES += [(how, c) for c in range(1, V) for how in ("stream if token at least", "token if token at least")]

P = torch.arange(N, device=D)
OFF = P[None, :] - P[:, None]                                               # [position, other position]
MASK = torch.stack([(OFF >= a) & (OFF <= b) for a, b in WINDOWS])           # own position included
BARE = MASK & (OFF != 0)


def read_index():
    out = []
    for how, k in READS:
        q = {"offset": P + k, "rotate": (P + k) % N, "mirror": N - 1 - P, "fixed": torch.full_like(P, k)}[how]
        out.append(torch.where((q >= 0) & (q < N), q, P))
    return torch.stack(out)


READ = read_index()


def steps(s):
    """[k, n, position] int8 -> [k, len(STEPS), n, position]: every step applied to every stream."""
    k, n, _ = s.shape
    f = s.half()
    out = [s[:, :, READ].permute(0, 2, 1, 3)]
    wide = f[:, None, :, None, :]                                           # stream, window, sequence, position, other position
    inside = MASK[None, :, None]
    top = torch.where(inside, wide, -1.).amax(-1)
    low = torch.where(inside, wide, 99.).amin(-1)
    out.append(torch.stack([top, low], 2).flatten(1, 2).to(torch.int8))
    other, own = f[:, :, None, :], f[:, :, :, None]
    relation = torch.stack([other == own, other < own, other > own], 1).float()                       # stream, relation, sequence, position, other
    out.append(torch.einsum("krnpq,wpq->krwnp", relation, BARE.float()).flatten(1, 2).to(torch.int8))
    c = torch.arange(V, device=D)[None, :, None, None]
    hit = torch.cat([s[:, None] == c, (s[:, None] >= c)[:, 1:]], 1).float()
    out.append(torch.einsum("kcnq,wpq->kcwnp", hit, MASK.float()).flatten(1, 2).to(torch.int8))
    near = []
    for r in (1, 2):
        for way in (OFF < 0, OFF > 0):
            ok = (relation[:, r] > 0) & way
            for score in (N - OFF.abs(), OFF.abs()):
                q = torch.where(ok, score, 0)
                best = q.argmax(-1)
                near.append(torch.where(q.amax(-1) > 0, s.gather(2, best), s))
    out.append(torch.stack(near, 1))
    order = s.sort(-1).values
    out.append(torch.stack([order, order.flip(-1)], 1))
    out.append(order.transpose(1, 2)[..., None].expand(k, N, n, N))
    return torch.cat(out, 1)


def merges(s, x):
    """[k, n, position], [n, position] -> [k, len(MERGES), n, position]."""
    x = x[None].expand_as(s)
    out = [torch.maximum(s, x), torch.minimum(s, x), (s + x) % V, (s - x).abs(), (s - x) % V, (x - s) % V]
    tests = [P < k for k in range(1, N)] + [P % 2 == 0] + [x >= c for c in range(1, V)]
    for t in tests:
        out += [torch.where(t, s, x), torch.where(t, x, s)]
    return torch.stack(out, 1).to(torch.int8)


def run(chain, x):
    """Apply a chain to [n, position]; -1 marks a value its table does not know."""
    s = x
    for kind, step in chain:
        if kind == "table":
            t = torch.full((V + 1,), -1, dtype=torch.int8, device=D)
            t[list(step)] = torch.tensor(list(step.values()), dtype=torch.int8, device=D)
            s = t[s.long()]
        else:
            full = [steps(b[None])[0, STEPS.index(step)] if kind == "step" else merges(b[None], c)[0, MERGES.index(step)]
                    for b, c in zip(s.split(1000), x.split(1000))]
            bad = s < 0
            s = torch.cat(full)
            if bad.any():
                s = torch.where(bad.any(1, keepdim=True), -1, s)
    return s


def unique(s, seen):
    """Indices of streams with new behaviour; `seen` holds hashes and is extended."""
    g = torch.Generator(D).manual_seed(1)
    r = torch.randint(-2 ** 62, 2 ** 62, (s.shape[1] * N,), generator=g, device=D)
    h = torch.cat([(b.flatten(1).long() * r).sum(1) for b in s.split(20000)])
    order = torch.argsort(h, stable=True)
    first = torch.ones_like(h, dtype=torch.bool)
    first[order[1:]] = h[order[1:]] != h[order[:-1]]
    keep = first & ~torch.isin(h, seen)
    return keep.nonzero()[:, 0], torch.cat([seen, h[keep]])


def grow(s, x, seen):
    """All new streams one step beyond s: (streams, parent index, move index)."""
    kept, parent, move = [], [], []
    size = len(STEPS) + len(MERGES)
    for i in range(0, len(s), 100):
        t = torch.cat([steps(s[i:i + 100]), merges(s[i:i + 100], x)], 1).flatten(0, 1)
        k, seen = unique(t, seen)
        kept.append(t[k])
        parent.append(i + k // size)
        move.append(k % size)
    return torch.cat(kept), torch.cat(parent), torch.cat(move), seen


def move_name(m):
    return ("step", STEPS[m]) if m < len(STEPS) else ("merge", MERGES[m - len(STEPS)])


def table_misses(s, y):
    """Misses on [k, n, position] of the best value table after each stream."""
    out = []
    for b in s.split(4000):
        key = b.flatten(1).long() * V + y.flatten().long()
        count = torch.zeros(len(b), V * V, device=D).scatter_add_(1, key, torch.ones_like(key, dtype=torch.float))
        out.append(key.shape[1] - count.view(-1, V, V).amax(2).sum(1))
    return torch.cat(out)


def merged_table_misses(s, x, y):
    """Misses of y = merge(table(stream), token) with the best table: [k, len(MERGES)]."""
    n = y.shape[0]
    constant = torch.arange(V, dtype=torch.int8, device=D)[:, None, None].expand(V, n, N)
    wrong = (merges(constant, x) != y).float().flatten(2)                   # value, merge, case
    out = []
    for b in s.split(2000):
        hot = torch.nn.functional.one_hot(b.flatten(1).long(), V).float()   # stream, case, value
        out.append(torch.einsum("kev,ume->kmvu", hot, wrong).amin(3).sum(2))
    return torch.cat(out)


def fit_table(chain, merge, x, y):
    """The best table after a chain (and before a merge)."""
    s = run(chain, x).flatten().long()
    keep = s >= 0
    if merge is None:
        good = torch.nn.functional.one_hot(y.flatten().long(), V)
    else:
        constant = torch.arange(V, dtype=torch.int8, device=D)[:, None, None].expand(V, *x.shape)
        good = (merges(constant, x)[:, MERGES.index(merge)] == y).flatten(1).T.long()
    count = torch.zeros(V, V, dtype=torch.long, device=D).index_add_(0, s[keep], good[keep])
    seen = torch.bincount(s[keep], minlength=V) > 0
    return {v: int(count[v].argmax()) for v in range(V) if seen[v]}


def search(x, y):
    """Best chain found, with its share of agreement on the learning sequences."""
    varied = torch.stack([(y == v).any(1) for v in range(V)]).sum(0) * 10 + torch.stack([(x == v).any(1) for v in range(V)]).sum(0)
    order = torch.argsort(varied, descending=True, stable=True)
    few = order[:FEW * 20:20]
    middle = torch.cat([few, order[torch.linspace(FEW * 20, len(order) - 1, MIDDLE - FEW, device=D).long()]])
    xm, ym = x[middle], y[middle]
    best = [0., 999, None]

    def offer(chain):
        agree = float((run(chain, x) == y).float().mean())
        cost = clauses(chain)
        if agree > best[0] + .0005 or (agree > best[0] - .0005 and cost < best[1]):
            best[:] = agree, cost, chain
        return agree

    def consider(misses, build, count=6):
        value, index = misses.topk(min(count, len(misses)), largest=False)
        for v, i in zip(value.tolist(), index.tolist()):
            if v <= value[0] + 2:
                offer(build(i))

    seen = torch.zeros(0, dtype=torch.long, device=D)
    _, seen = unique(xm[None], seen)
    streams, history = xm[None], [[]]
    for depth in range(1, 4):
        if depth < 3:
            new, parent, move, seen = grow(streams, xm, seen)
            old = history
            name = lambda i: chain_of(old, parent, move, i)
            consider((new != ym).flatten(1).sum(1), name)
            consider(table_misses(new, ym), lambda i: with_table(name(i), None, x, y))
            if depth == 1 or best[0] < 1 - MAX_ERROR:
                m = merged_table_misses(new, xm, ym)
                consider(m.flatten(), lambda i: with_table(name(i // len(MERGES)), MERGES[i % len(MERGES)], x, y))
            streams, history = new, Lazy(old, parent, move)
        else:
            size, found = len(STEPS) + len(MERGES), []
            for i in range(0, len(streams), 1000):
                s = streams[i:i + 1000, :FEW]
                t = torch.cat([steps(s), merges(s, xm[:FEW])], 1)
                misses = (t != ym[:FEW]).flatten(2).sum(2).flatten()
                k = (misses <= 1).nonzero()[:, 0]
                found.append(torch.stack([i * size + k, misses[k]], 1))
            found = torch.cat(found)
            found = found[torch.argsort(found[:, 1], stable=True)][:60000, 0]
            if len(found):
                exact = []
                for part in found.split(200):
                    s = streams[part // size]
                    t = torch.cat([steps(s), merges(s, xm)], 1)[torch.arange(len(part), device=D), part % size]
                    exact.append((t != ym).flatten(1).sum(1))
                consider(torch.cat(exact), lambda i: history[int(found[i]) // size] + [move_name(int(found[i]) % size)])
        if best[0] >= 1 - MAX_ERROR:
            break
    while True:                                                             # drop any step that is not needed
        before = clauses(best[2])
        for i in range(len(best[2])):
            if len(best[2]) > 1 and i < len(best[2]):
                offer(best[2][:i] + best[2][i + 1:])
        if clauses(best[2]) == before:
            return best[2], best[0]


class Lazy:
    """Chains of a layer, spelled out on request."""

    def __init__(self, old, parent, move):
        self.old, self.parent, self.move = old, parent, move

    def __getitem__(self, i):
        return chain_of(self.old, self.parent, self.move, i)


def chain_of(old, parent, move, i):
    return old[int(parent[i])] + [move_name(int(move[i]))]


def with_table(chain, merge, x, y):
    chain = chain + [("table", fit_table(chain, merge, x, y))]
    return chain if merge is None else chain + [("merge", merge)]


def step_rules(kind, step, a, b, m):
    """Clauses defining stream b(I,P,V) from stream a; one clause a line."""
    head, own = f"{b}(I,P,V) :- ", f"{a}(I,P,C)"
    if kind == "table":
        return [f"{m}({u},{v})." for u, v in step.items()] + [f"{head}{own}, {m}(C,V)."]
    how, k = step[0], step[1]
    if kind == "merge":
        both = f"{a}(I,P,S), tok(I,P,X)"
        plain = {"max with token": "V=max(S,X)", "min with token": "V=min(S,X)", "sum mod": f"V=(S+X)%{V}", "difference": "V=max(S-X,X-S)",
                 "minus token mod": f"V=(S-X+{V})%{V}", "token minus mod": f"V=(X-S+{V})%{V}"}
        if how in plain:
            return [f"{head}{both}, {plain[how]}."]
        yes, no = {"below": (f"P<{k}", f"P>={k}"), "position": ("P%2=0", "P%2=1"), "least": (f"X>={k}", f"X<{k}")}[how.split()[-1]]
        first, second = ("S", "X") if how.startswith("stream") else ("X", "S")
        return [f"{head}{both}, {yes}, V={first}.", f"{head}{both}, {no}, V={second}."]
    if how == "offset":
        return [f"{head}{own}, {a}(I,P+({k}),V).", f"{head}{a}(I,P,V), P+({k})<0." if k < 0 else f"{head}{a}(I,P,V), P+({k})>{N - 1}."]
    if how in ("rotate", "mirror", "fixed"):
        return [f"{head}{own}, {a}(I,{ {'rotate': f'(P+{k})%{N}', 'mirror': f'{N - 1}-P', 'fixed': k}[how] },V)."]
    if how in ("sort up", "sort down", "rank"):
        r = {"sort up": "P", "sort down": f"{N - 1}-P", "rank": k}[how]
        return [f"{head}{own}, {a}(I,_,V), L = count : {{ {a}(I,_,T), T<V }}, E = count : {{ {a}(I,_,T), T<=V }}, L<={r}, {r}<E."]
    if how.split()[0] in ("closest", "farthest"):
        test = f"T{'<' if 'smaller' in how else '>'}C, R{'<' if k == 'before' else '>'}P"
        pick = "max" if how.startswith("closest") == (k == "before") else "min"
        return [f"{head}{own}, Q = {pick} R : {{ {a}(I,R,T), {test} }}, {a}(I,Q,V).",
                f"{head}{own}, 0 = count : {{ {a}(I,R,T), {test} }}, V=C."]
    lo, hi = step[-1]
    near = "".join([f", R>=P+({lo})" if lo > 1 - N else "", f", R<=P+({hi})" if hi < N - 1 else ""])
    if how in ("max", "min"):
        return [f"{head}{own}, V = {how} T : {{ {a}(I,R,T){near} }}."]
    test = {"count value": f"T={k}", "count at least": f"T>={k}", "count equal": "T=C, R!=P", "count smaller": "T<C", "count larger": "T>C"}[how]
    return [f"{head}{own}, V = count : {{ {a}(I,R,T), {test}{near} }}."]


def rules(chain):
    out, a = [], "tok"
    for i, (kind, step) in enumerate(chain, 1):
        out.append((f"// step {i}: {'table of values' if kind == 'table' else step}", step_rules(kind, step, a, f"s{i}", f"m{i}")))
        a = f"s{i}"
    return out + [("// answer", [f"cdecide(I,V) :- query(I,P), {a}(I,P,V)."])]


def clauses(chain):
    return sum(len(r) for _, r in rules(chain))


def circuit(chain):
    text = [".decl query(i:number, p:number)", ".input query", ".decl cdecide(inst:number, out:number)"]
    for i, (kind, _) in enumerate(chain, 1):
        text += [f".decl s{i}(i:number, p:number, v:number)"] + ([f".decl m{i}(v:number, w:number)"] if kind == "table" else [])
    for note, r in rules(chain):
        text += [note, *r]
    return "\n".join(text) + "\n"


def judge(job):
    text, x, answer = job
    tok, query, ref, dom = [], [], [], []
    for s, (row, a) in enumerate(zip(x.tolist(), answer.tolist())):
        for p in range(N):
            i = s * N + p
            tok += [f"{i}\t{r}\t{t}\n" for r, t in enumerate(row)]
            query.append(f"{i}\t{p}\n")
            ref.append(f"{i}\t{a[p]}\n")
            dom.append(f"{i}\n")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "circuit.dl"
        path.write_text(text)
        r = check(ROOT / "dl/equiv.dl", path, {"tok": "".join(tok), "query": "".join(query), "ref": "".join(ref), "domain": "".join(dom)}, {k: int for k in KEYS})
    if "error" in r:
        raise SystemExit(str(r)[:1500])
    return {k: r[k] for k in KEYS}


def meets(got, answer):
    """The finish line, without the clause limit."""
    some = got >= 0
    return bool(some.mean() >= COMPLETE and (got != answer)[some].mean() <= MAX_ERROR)


def study(path, pool):
    begun = time.time()
    z = np.load(path)
    x, y = (torch.from_numpy(z[k]).to(D) for k in ("x", "answer"))
    learn, late = slice(0, LEARN), slice(LEARN, None)
    single = [("table", fit_table([], None, x[learn], y[learn]))]
    truth = z["answer"][late]
    if meets(run(single, x)[late].cpu().numpy(), truth):
        return {"verdict": "left out"}
    chain, agree = search(x[learn], y[learn])
    seconds = time.time() - begun
    got = run(chain, x)[late].cpu().numpy()
    counts = {"ndomain": int(truth.size), "nmiss": int(((got >= 0) & (got != truth)).sum()), "nuncov": int((got < 0).sum())}
    text = circuit(chain)
    result = {"clauses": clauses(chain), "coverage": 1 - counts["nuncov"] / truth.size, "error": counts["nmiss"] / max(1, truth.size - counts["nuncov"]),
              "learning_agreement": agree, "counts": counts, "search_seconds": round(seconds, 1)}
    if meets(got, truth):                                                   # the verdict comes from Datalog; clear misses are not replayed
        parts = list(pool.map(judge, [(text, a, b) for a, b in zip(np.array_split(z["x"][late], 24), np.array_split(truth, 24))]))
        total = {k: sum(p[k] for p in parts) for k in KEYS}
        assert all(total[k] == v for k, v in counts.items()) and not total["nmissing"] and not total["ninvalid"], (total, counts)
        result["judged_by_datalog"] = True
        good = result["clauses"] <= MAX_CLAUSES
    else:
        good = False
    odd = run(chain, torch.from_numpy(z["odd_x"]).to(D)).cpu().numpy()
    return {"verdict": "recovered" if good else "missed", **result, "unusual_agreement": float((odd == z["odd_answer"]).mean()),
            "chain": [[k, sorted(s.items()) if k == "table" else s] for k, s in chain], "circuit": text}


def main():
    out, results = Path(sys.argv[1]), {}
    with ProcessPoolExecutor(min(12, os.cpu_count() or 1)) as pool, torch.no_grad():
        for path in sys.argv[2:]:
            r = results[Path(path).stem] = study(path, pool)
            shown = " > ".join("table" if k == "table" else str(s) for k, s in r.get("chain", []))
            print(Path(path).stem, r["verdict"], *(f"{k}={r[k]:.5g}" for k in ("clauses", "coverage", "error", "unusual_agreement", "search_seconds") if k in r), shown, flush=True)
            out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
