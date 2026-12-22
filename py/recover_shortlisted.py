"""Recover two-operation programs with one unlisted operation, using the richer language of rich_steps. Protocol: docs/unlisted-operations-protocol.md.

usage: recover_shortlisted.py OUT.json HOST.npz...        (torch; GPU used if present)
Order: the old search; one rich step then a listed step; a listed step then one rich step. Listed first steps are tried in the order in which
the model's internal states encode their results (weights.pt beside the host file; without it, in list order). The order saves time and
never excludes anything.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import compose_program as old
import general_steps as wide
import recover_unlisted as base
import rich_steps as rich

N, V, D = old.N, old.V, old.D
SIZE = base.SIZE


def run(chain, x):
    s = x
    for link in chain:
        if link[0] == "rich":
            t = rich.apply(link[1], s.clamp_min(0))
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
        r = rich.step_rules(step, a, b) if kind == "rich" else wide.general_rules(step, a, b) if kind == "general" else old.step_rules(kind, step, a, b, f"m{i}")
        out.append((f"// step {i}: {'table of values' if kind == 'table' else step}", r))
        a = b
    return out + [("// answer", [f"cdecide(I,V) :- query(I,P), {a}(I,P,V)."])]


def clauses(chain):
    return sum(len(r) for _, r in rules(chain))


def circuit(chain):
    text = [".decl query(i:number, p:number)", ".input query", ".decl cdecide(inst:number, out:number)"]
    for i, (kind, _) in enumerate(chain, 1):
        b = f"s{i}"
        text += rich.declarations(b) if kind == "rich" else wide.general_declarations(b) if kind == "general" else [f".decl {b}(i:number, p:number, v:number)"]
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


def sample(x, y):
    """12 sequences with varied answers, then 52 more. Not the most varied ones: that is where a model's rare slips are."""
    varied = torch.stack([(y == v).any(1) for v in range(V)]).sum(0) * 10 + torch.stack([(x == v).any(1) for v in range(V)]).sum(0)
    order = torch.argsort(varied, descending=True, stable=True)
    return torch.cat([order[torch.linspace(len(order) // 40, len(order) // 2, old.FEW, device=D).long()], order[torch.linspace(1, len(order) - 2, old.MIDDLE - old.FEW, device=D).long()]])


def unlisted(s):
    """Every rich and general step on s: (streams, naming function)."""
    yield from (( t, lambda i, f=f: ("rich", f(i))) for t, f in rich.all_streams(s))
    yield wide.general(s), lambda i: ("general", wide.STEPS[i])


def internal_order(host, x, streams):
    """Listed first steps, best encoded first: the share of a result's variance that some layer explains linearly."""
    weights = Path(host).parent / "weights.pt"
    name = re.fullmatch(r"host(\d+)", Path(host).stem)
    if not (name and weights.exists()):
        return list(range(len(streams)))
    w = {k: v[int(name[1])].float().to(D) for k, v in torch.load(weights, weights_only=True).items()}
    b, width = x.shape[0], w["tok"].shape[1]
    norm = lambda h: F.layer_norm(h, (width,))
    h = (w["tok"][x.long()] + w["pos"][None]).reshape(b * N, width)
    hot = F.one_hot(streams.flatten(1).long(), V + 1).float()
    hot = hot - hot.mean(1, keepdim=True)
    best = torch.zeros(len(streams), device=D)
    for i in range(sum(k.startswith("qkv") for k in w)):
        q, k, v = (norm(h) @ w[f"qkv{i}"]).reshape(b, N, 3, -1, width // 4).permute(2, 0, 3, 1, 4)
        pattern = torch.softmax(q @ k.transpose(-1, -2) * (width // 4) ** -.5, -1)
        h = h + (pattern @ v).transpose(1, 2).reshape(b * N, width) @ w[f"o{i}"]
        h = h + F.gelu(norm(h) @ w[f"up{i}"] + w[f"bias{i}"]) @ w[f"down{i}"]
        c = h - h.mean(0)
        size, axes = torch.linalg.eigh((c.T @ c).double().cpu())           # an orthonormal basis of what the layer encodes
        keep = size > size[-1] * 1e-8
        u = c @ (axes[:, keep] / size[keep].sqrt()).float().to(D)
        best = torch.maximum(best, (torch.einsum("cr,kcv->krv", u, hot) ** 2).sum((1, 2)) / (hot ** 2).sum((1, 2)).clamp_min(1e-6))
    return best.argsort(descending=True).tolist()


def search_rich_first(x, y, best, some):
    """One unlisted step, then nothing, a value table, or a listed step."""
    xm, ym = x[some], y[some]
    seen, kept, names = torch.zeros(0, dtype=torch.long, device=D), [], []
    for t, name in unlisted(xm):
        for part in range(0, len(t), 30000):
            k, seen = old.unique(t[part:part + 30000], seen)
            kept.append(t[part:part + 30000][k])
            names.append((name, part + k))
    ends = np.cumsum([len(k) for k in kept])

    def named(i):
        c = int(np.searchsorted(ends, i, side="right"))
        name, where = names[c]
        return name(int(where[i - (ends[c - 1] if c else 0)]))
    streams = torch.cat(kept)
    exact = torch.cat([(b != ym).flatten(1).sum(1) for b in streams.split(50000)])
    for i in exact.topk(8, largest=False).indices.tolist():
        best.offer([named(i)])
    for i in old.table_misses(streams, ym).topk(8, largest=False).indices.tolist():
        best.offer_with_table([named(i)])
    if best.done:
        return
    few, yf, found = slice(0, old.FEW), ym[:old.FEW], []
    for i in range(0, len(streams), 1500):
        s = streams[i:i + 1500, few]
        for shift, t in ((0, old.steps(s)), (len(old.STEPS), old.merges(s, xm[few]))):
            misses = (t != yf).flatten(2).sum(2)
            a, b = (misses <= 1).nonzero(as_tuple=True)
            found.append((misses[a, b], (i + a) * SIZE + shift + b))
    code = base.lowest(found, 1_000_000)[0].sort().values
    again, which = [], torch.unique(code // SIZE)
    for part in which.split(400):                                           # each stream once, with all of its candidate steps
        k = code[torch.isin(code // SIZE, part)]
        t = torch.cat([old.steps(streams[part]), old.merges(streams[part], xm)], 1)
        misses = (t != ym).flatten(2).sum(2)[torch.searchsorted(part, k // SIZE), k % SIZE]
        again.append((misses, k))
    if again:
        for c in base.lowest(again, 12)[0].tolist():
            best.offer([named(c // SIZE), old.move_name(c % SIZE)])


def search_rich_last(x, y, best, some, host):
    """A listed step, then one unlisted step."""
    xm, ym = x[some], y[some]
    _, seen = old.unique(xm[None], torch.zeros(0, dtype=torch.long, device=D))
    first, _, move, _ = old.grow(xm[None], xm, seen)
    probe = torch.cat([some, torch.arange(192, device=D)])
    encoded = torch.stack([run([old.move_name(m)], x[probe]) for m in move.tolist()])
    few, yf = slice(0, old.FEW), ym[:old.FEW]
    for tried, i in enumerate(internal_order(host, x[probe], encoded), 1):
        for part, target in ((few, yf), (slice(None), ym)):                 # crowded ties on 12 sequences are settled on all 64
            found, close = [], 0
            for t, name in unlisted(first[i][part]):
                misses = (t != target).flatten(1).sum(1)
                close += int((misses <= 1).sum())
                value, k = misses.topk(12, largest=False)
                found += [(v, name, j) for v, j in zip(value.tolist(), k.tolist())]
            if close <= 12:
                break
        found.sort(key=lambda f: f[0])
        limit = max(1, found[0][0]) if tried <= 3 else 1                    # near misses are only worth a look for the best encoded
        for v, name, j in found[:12]:
            if v <= limit:
                best.offer([old.move_name(int(move[i])), name(j)])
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
        tried = search_rich_last(x, y, best, some, host)
    best.simplify()
    return best.chain, best.agree, False, tried


def study(path, pool):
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


def main():
    out, results = Path(sys.argv[1]), {}
    with ProcessPoolExecutor(min(5, os.cpu_count() or 1)) as pool, torch.no_grad():
        for path in sys.argv[2:]:
            r = results[Path(path).stem] = study(path, pool)
            shown = " > ".join("table" if k == "table" else str(s) for k, s in r.get("chain", []))
            print(Path(path).stem, r["verdict"], *(f"{k}={r[k]:.5g}" for k in ("clauses", "error", "search_seconds", "first_steps_tried") if r.get(k) is not None), r.get("why", ""), shown, flush=True)
            out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
