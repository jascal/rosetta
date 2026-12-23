"""Recover long chains of listed operations, one step at a time, guided by the model's internal states.

usage: recover_long_programs.py OUT.json GUIDE HOST.npz...        (torch; GPU used if present; weights.pt beside the host files)
GUIDE: own (the model's own states), other (the states of the next model in the file: same cost, wrong guide), none (random order), or
answers (the model's answers in place of its states).
Must not import generate_programs. Language, answers and judging are those of compose_program.py.

A chain is grown forwards. Every stream one step further is scored by how much of the model's states it explains beyond what the tokens
themselves explain; the best are kept. From every kept stream the last step, or the last two, are found by comparing with the answers.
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

N, V, D = old.N, old.V, old.D
SIZE = len(old.STEPS) + len(old.MERGES)
PROBE, KEPT = 128, 300_000
THREE, PARENTS = 1_500, (3_000, 20_000)                                     # two-step results that get any three last steps; that are extended, first and second time


def states(weights, i, x):
    """What each attention and each feed-forward block leaves behind: [part][case, width]."""
    w = {k: v[i].float().to(D) for k, v in weights.items()}
    b, width = len(x), w["tok"].shape[1]
    norm = lambda h: F.layer_norm(h, (width,))
    h, out = (w["tok"][x.long()] + w["pos"][None]).reshape(b * N, width), []
    for i in range(sum(k.startswith("qkv") for k in w)):
        q, k, v = (norm(h) @ w[f"qkv{i}"]).reshape(b, N, 3, -1, width // 4).permute(2, 0, 3, 1, 4)
        pattern = torch.softmax(q @ k.transpose(-1, -2) * (width // 4) ** -.5, -1)
        h = h + (pattern @ v).transpose(1, 2).reshape(b * N, width) @ w[f"o{i}"]
        out.append(h)
        h = h + F.gelu(norm(h) @ w[f"up{i}"] + w[f"bias{i}"]) @ w[f"down{i}"]
        out.append(h)
    return out


def basis(m, floor=1e-6):
    m = m.double()
    size, axes = torch.linalg.eigh(m.T @ m)
    keep = size > size[-1] * floor
    return (m @ (axes[:, keep] / size[keep].sqrt())).float()


def which_value(s):
    """[k, case] -> [case, k * value]: true where a stream has the value."""
    return (s.T[:, :, None] == torch.arange(V, dtype=torch.int8, device=D)).flatten(1)


class Guide:
    """Scores streams on the probe sequences. A stream is described by which value it has where, not by the size of the values."""

    def __init__(self, x, parts):
        rows, place = len(x) * N, torch.arange(N, device=D).repeat(len(x))
        self.plain = basis(torch.cat([F.one_hot(place * V + x.flatten().long(), N * V).float(), F.one_hot(place, N).float()], 1))        # own token and place
        self.rows, self.eye, raw = rows, torch.eye(V, device=D), []
        for h in parts:
            h = h - self.plain @ (self.plain.T @ h)
            raw.append(h / h.pow(2).sum().sqrt())
        whole = torch.cat(raw, 1).double()
        size, axes = torch.linalg.eigh(whole.T @ whole)
        self.model = (whole @ axes[:, -64:]).float()                        # what is left, strongest directions last
        one = torch.cat([torch.ones(rows, 1, device=D), self.model[:, -16:]], 1).view(len(x), N, -1)
        blocks = [one] + [torch.zeros_like(one).index_add_(1, q, one) for q in old.READ]                 # as it is, then read from another place
        self.blocks = torch.stack(blocks).flatten(1, 2).transpose(1, 2).half()                          # [block, feature, case]

    def quick(self, s):
        """[k, 2]: how much of the states a stream explains as it is, and in the best of all moved copies. Rough: ignores overlap with the tokens."""
        out, (blocks, features, _) = [], self.blocks.shape
        lay = self.blocks.flatten(0, 1)
        for b in s.flatten(1).split(4000):
            seen = (lay @ which_value(b).half()).view(blocks, features, len(b), V).float()
            got = (seen[:, 1:].pow(2).sum(1) / seen[:, 0].clamp_min(8)).sum(2)
            out.append(torch.stack([got[0], got.amax(0)], 1))
        return torch.cat(out)

    def exact(self, s):
        """The first of the two, beyond what the own token and place explain."""
        out, both = [], torch.cat([self.plain, self.model], 1).T
        for b in s.flatten(1).split(5000):
            hot = which_value(b).float()
            plain, model = (both @ hot).view(len(both), len(b), V).transpose(0, 1).split([self.plain.shape[1], self.model.shape[1]], 1)
            gram = torch.diag_embed(hot.sum(0).view(-1, V)) - plain.transpose(1, 2) @ plain
            root = torch.linalg.cholesky_ex(gram + self.rows * .003 * self.eye)[0]
            got = torch.linalg.solve_triangular(root, model.transpose(1, 2), upper=False).pow(2).sum((1, 2)).nan_to_num(0.)
            out.append(torch.where(gram.diagonal(dim1=1, dim2=2).sum(1) > self.rows * .02, got, 0))
        return torch.cat(out)


class Endings:
    """For a few sequences: is a row of values one step, or one value table, away from the model's answers there? Worked out once per row."""

    def __init__(self, x, y, children, rows=8):
        self.x, self.y, self.children, self.rows = x[:rows], y[:rows], children, rows
        self.known = torch.zeros(rows, V ** N, dtype=torch.uint8, device=D)                              # 1: worked out, 2: one step away, 4: one table away
        self.power, self.bit = V ** torch.arange(N, device=D), 2 ** torch.arange(63, device=D)
        words = (SIZE + 62) // 63
        self.codes = [torch.zeros(0, dtype=torch.long, device=D) for _ in range(rows)]                   # sorted rows that are one step away
        self.which = [torch.zeros(0, words, dtype=torch.long, device=D) for _ in range(rows)]            # and by which steps, as bits

    def work_out(self, q, new):
        for c in new.split(20000):
            s = (c[:, None] // self.power % V).to(torch.int8)
            hit = torch.cat([(self.children(b[:, None], self.x[q:q + 1]) == self.y[q]).all(3)[:, :, 0] for b in s.split(5000)])
            step = hit.any(1)
            same, clash = s[:, :, None] == s[:, None], self.y[q][:, None] != self.y[q][None]
            self.known[q][c] = 1 + 2 * step.to(torch.uint8) + 4 * (~(same & clash).flatten(1).any(1)).to(torch.uint8)
            padded = F.pad(hit[step].long(), (0, self.which[q].shape[1] * 63 - SIZE)).view(-1, self.which[q].shape[1], 63)
            codes = torch.cat([self.codes[q], c[step]])
            order = codes.argsort()
            self.codes[q], self.which[q] = codes[order], torch.cat([self.which[q], (padded * self.bit).sum(2)])[order]

    def near(self, t):
        """Indices of the streams [k, rows, place] that are near on every sequence: (by the same step, by a table each)."""
        state, k = torch.full((len(t),), 7, dtype=torch.uint8, device=D), torch.arange(len(t), device=D)
        for q in range(self.rows):
            if not len(k):
                break
            code = (t[k, q].long() * self.power).sum(1)
            got = self.known[q][code]
            new = code[got == 0].unique()
            if len(new):
                self.work_out(q, new)
                got = self.known[q][code]
            state[k] &= got
            k = k[state[k] > 1]
        stepped, common = k[(state[k] & 2) > 0], -1
        for q in range(self.rows):
            if len(stepped):
                common = common & self.which[q][torch.searchsorted(self.codes[q], (t[stepped, q].long() * self.power).sum(1))]
                some = (common != 0).any(1)
                stepped, common = stepped[some], common[some]
        return stepped, k[(state[k] & 4) > 0]


class Search:
    def __init__(self, x, y, guide, seed=0):
        self.x, self.y = x, y
        varied = torch.stack([(y == v).any(1) for v in range(V)]).sum(0) * 10 + torch.stack([(x == v).any(1) for v in range(V)]).sum(0)
        order = torch.argsort(varied, descending=True, stable=True)
        few = order[len(order) // 40:][:old.FEW * 20:20]
        self.xm, self.ym = (z[torch.cat([few, order[torch.linspace(1, len(order) - 2, old.MIDDLE - old.FEW, device=D).long()]])] for z in (x, y))
        self.xp = torch.cat([self.xm, x[:PROBE - old.MIDDLE]])              # the probe starts with the sequences used for comparing
        self.guide = guide(self.xp) if guide else None
        self.random = torch.Generator(D).manual_seed(seed)
        self.best = (0., 999, [])
        self.endings = Endings(self.xm, self.ym, self.children)

    @property
    def done(self):
        return self.best[0] >= 1 - old.MAX_ERROR

    def offer(self, chain):
        agree, cost = float((old.run(chain, self.x) == self.y).float().mean()), old.clauses(chain)
        if agree > self.best[0] + .0005 or (agree > self.best[0] - .0005 and cost < self.best[1]):
            self.best = agree, cost, chain

    def children(self, s, x):
        return torch.cat([old.steps(s), old.merges(s, x)], 1)

    def grow(self, streams, seen):
        """The best supported new streams one step beyond: (streams, parent, move), best first, the two scores taking turns."""
        kept, score, code, floor = [], [], [], torch.full((2,), -1., device=D)
        for i in range(0, len(streams), 40):
            t = self.children(streams[i:i + 40], self.xp).flatten(0, 1)
            v = self.guide.quick(t) if self.guide else torch.rand(len(t), 1, generator=self.random, device=D).expand(-1, 2)
            k = (v > floor).any(1).nonzero()[:, 0]
            kept.append(t[k])
            score.append(v[k])
            code.append(i * SIZE + k)
            if sum(map(len, kept)) > 2 * KEPT:
                kept, score, code, floor = self.prune(kept, score, code, seen)
        (s,), (v,), (c,), _ = self.prune(kept, score, code, seen)
        if self.guide:
            v = torch.stack([self.guide.exact(s), v[:, 1]], 1)
        turn = v.argsort(0, descending=True).argsort(0).amin(1).argsort(stable=True)
        s, c = s[turn], c[turn]
        return s, c // SIZE, c % SIZE, torch.cat([seen, self.hashed(s)])

    def hashed(self, s):
        g = torch.Generator(D).manual_seed(1)
        r = torch.randint(-2 ** 62, 2 ** 62, (s.shape[1] * N,), generator=g, device=D)
        return torch.cat([(b.flatten(1).long() * r).sum(1) for b in s.split(20000)])

    def prune(self, kept, score, code, seen):
        s, v, c = torch.cat(kept), torch.cat(score), torch.cat(code)
        h = self.hashed(s)
        order = torch.argsort(h, stable=True)
        first = torch.ones_like(h, dtype=torch.bool)
        first[order[1:]] = h[order[1:]] != h[order[:-1]]
        k = (first & ~torch.isin(h, seen)).nonzero()[:, 0]
        floor = torch.full((2,), -1., device=D)
        if len(k) > KEPT:
            floor = v[k].topk(KEPT // 2, dim=0).values[-1]
            k = k[(v[k] >= floor).any(1)][:KEPT]
        return [s[k]], [v[k]], [c[k]], floor

    def consider(self, misses, build, count=6):
        value, index = misses.topk(min(count, len(misses)), largest=False)
        for v, i in zip(value.tolist(), index.tolist()):
            if v <= value[0] + 2:
                self.offer(build(i))

    def last_step(self, streams, name):
        """streams on the comparing sequences; name(i) is the chain of stream i."""
        ym = self.ym
        self.consider((streams != ym).flatten(1).sum(1), name)
        self.consider(old.table_misses(streams, ym), lambda i: old.with_table(name(i), None, self.x, self.y))
        m = old.merged_table_misses(streams[:20000], self.xm, ym)
        self.consider(m.flatten(), lambda i: old.with_table(name(i // len(old.MERGES)), old.MERGES[i % len(old.MERGES)], self.x, self.y))
        code = self.close(streams)
        if len(code):
            exact = []
            for part in code.split(200):
                t = self.children(streams[part // SIZE], self.xm)[torch.arange(len(part), device=D), part % SIZE]
                exact.append((t != ym).flatten(1).sum(1))
            self.consider(torch.cat(exact), lambda i: name(int(code[i]) // SIZE) + [old.move_name(int(code[i]) % SIZE)])

    def close(self, streams, most=60000):
        found, few = [], slice(0, old.FEW)
        quick = slice(0, 3)                                                 # nearly every pair already fails on three sequences
        for i in range(0, len(streams), 4000):
            s = streams[i:i + 4000]
            hopeful = ((self.children(s[:, quick], self.xm[quick]) != self.ym[quick]).flatten(2).sum(2) <= 1).any(1).nonzero()[:, 0]
            for k in hopeful.split(1000):
                misses = (self.children(s[k][:, few], self.xm[few]) != self.ym[few]).flatten(2).sum(2)
                a, b = (misses <= 1).nonzero(as_tuple=True)
                found.append(torch.stack([(i + k[a]) * SIZE + b, misses[a, b]], 1))
        found = torch.cat(found) if found else torch.zeros(0, 2, dtype=torch.long, device=D)
        return found[torch.argsort(found[:, 1], stable=True)][:most, 0]

    def last_two(self, streams, name):
        """Any two steps after each stream, or one step and a value table; name(i) is the chain of stream i."""
        few, found, tabled = slice(0, old.FEW), [], []
        xf, yf = self.xm[few], self.ym[few]
        for i in range(0, len(streams), 100):
            t = self.children(streams[i:i + 100, few], xf).flatten(0, 1)
            stepped, mapped = self.endings.near(t)
            if len(mapped):                                                 # one table for all sequences, not one each
                misses = old.table_misses(t[mapped], yf)
                k = misses <= 1
                tabled.append(torch.stack([i * SIZE + mapped[k], misses[k].long()], 1))
            for k in stepped.split(500):
                misses = (self.children(t[k], xf) != yf).flatten(2).sum(2)
                a, b = (misses <= 1).nonzero(as_tuple=True)
                found.append(torch.stack([(i * SIZE + k[a]) * SIZE + b, misses[a, b]], 1))
        spell = lambda c: name(c // SIZE) + [old.move_name(c % SIZE)]
        pick = lambda z, most: (lambda t: t[torch.argsort(t[:, 1], stable=True)][:most, 0])(torch.cat(z)) if z else []
        code = pick(tabled, 20000)
        if len(code):
            again = torch.cat([old.table_misses(self.one_each(streams, c), self.ym) for c in code.split(200)])
            self.consider(again, lambda i: old.with_table(spell(int(code[i])), None, self.x, self.y))
        code = pick(found, 20000)
        if len(code):
            again = torch.cat([(self.one_each(self.one_each(streams, c // SIZE), c % SIZE, direct=True) != self.ym).flatten(1).sum(1) for c in code.split(200)])
            self.consider(again, lambda i: spell(int(code[i]) // SIZE) + [old.move_name(int(code[i]) % SIZE)])

    def last_three(self, streams, name):
        for i in range(0, len(streams), 100):
            t = self.children(streams[i:i + 100], self.xm).flatten(0, 1)
            k = first_of_each(t.flatten(1))
            self.last_two(t[k], lambda j, i=i, k=k: name(i + int(k[j]) // SIZE) + [old.move_name(int(k[j]) % SIZE)])
            if self.done:
                return

    def one_each(self, streams, code, direct=False):
        """One chosen step for each stream: code is stream * SIZE + move, or just the move."""
        s = streams if direct else streams[code // SIZE]
        return self.children(s, self.xm)[torch.arange(len(code), device=D), code % SIZE]

    def go(self):
        """Chains of four steps are all tried. Longer ones start from the two-step and three-step results that the guide puts first."""
        self.found_in = "nothing"
        for name in self.stages():
            if self.done:
                self.found_in = name
                break
        self.simplify()
        return self.best[2], self.best[0], self.found_in

    def stages(self):
        start = Names(None, None, None)
        one, parent, move, seen = self.grow(self.xp[None], self.hashed(self.xp[None]))
        first = Names(start, parent, move)
        self.last_step(one[:, :old.MIDDLE], first)
        yield "two steps"
        two, parent, move, seen = self.grow(one, seen)
        second = Names(first, parent, move)
        self.last_step(two[:, :old.MIDDLE], second)
        yield "three steps"
        self.last_two(two[:, :old.MIDDLE], second)
        yield "four steps"
        for number, parents in enumerate(PARENTS, 1):
            three, parent, move, seen = self.grow(two[:parents], seen)
            third = Names(second, parent, move)
            self.last_step(three[:, :old.MIDDLE], third)
            self.last_two(three[:, :old.MIDDLE], third)
            yield f"three guided steps, pass {number}"
            if number == 1:
                self.last_three(two[:THREE, :old.MIDDLE], second)
                yield "two guided steps"

    def simplify(self):
        while True:
            before = self.best[1]
            for i in range(len(self.best[2])):
                if len(self.best[2]) > 1 and i < len(self.best[2]):
                    self.offer(self.best[2][:i] + self.best[2][i + 1:])
            if self.best[1] == before:
                return


def first_of_each(rows):
    g = torch.Generator(D).manual_seed(2)
    h = (rows.long() * torch.randint(-2 ** 62, 2 ** 62, (rows.shape[1],), generator=g, device=D)).sum(1)
    order = torch.argsort(h, stable=True)
    first = torch.ones_like(h, dtype=torch.bool)
    first[order[1:]] = h[order[1:]] != h[order[:-1]]
    return first.nonzero()[:, 0]


class Names:
    """Chains of a layer, spelled out on request."""

    def __init__(self, before, parent, move):
        self.before, self.parent, self.move = before, parent, move

    def __call__(self, i):
        return [] if self.before is None else self.before(int(self.parent[i])) + [old.move_name(int(self.move[i]))]


def guide_for(path, how, x=None, y=None):
    if how == "none":
        return None
    if how == "answers":                                                    # the probe is made of learning sequences, so their answers are known
        return lambda probe: Guide(probe, [F.one_hot(answers_on(probe, x, y).flatten().long(), V).float()])
    weights = torch.load(Path(path).parent / ("control_weights.pt" if Path(path).stem.startswith("control") else "weights.pt"), weights_only=True)
    i = int(re.search(r"(\d+)$", Path(path).stem)[1])
    if how == "other":
        i = (i + 1) % len(weights["tok"])
    return lambda x: Guide(x, states(weights, i, x))


def answers_on(probe, x, y):
    power = V ** torch.arange(N, device=D)
    order = (x.long() * power).sum(1).sort()
    return y[order.indices[torch.searchsorted(order.values, (probe.long() * power).sum(1))]]


def study(path, how, pool):
    begun = time.time()
    z = np.load(path)
    x, y = (torch.from_numpy(z[k]).to(D) for k in ("x", "answer"))
    learn, late = slice(0, old.LEARN), slice(old.LEARN, None)
    truth = z["answer"][late]
    chain, agree, depth = Search(x[learn], y[learn], guide_for(path, how, x[learn], y[learn])).go()
    seconds = time.time() - begun
    got = old.run(chain, x)[late].cpu().numpy()
    counts = {"ndomain": int(truth.size), "nmiss": int(((got >= 0) & (got != truth)).sum()), "nuncov": int((got < 0).sum())}
    text, good = old.circuit(chain), False
    if old.meets(got, truth):                                               # the verdict comes from Datalog; clear misses are not replayed
        parts = list(pool.map(old.judge, [(text, a, b) for a, b in zip(np.array_split(z["x"][late], 24), np.array_split(truth, 24))]))
        total = {k: sum(p[k] for p in parts) for k in old.KEYS}
        assert all(total[k] == v for k, v in counts.items()) and not total["nmissing"] and not total["ninvalid"], (total, counts)
        good = old.clauses(chain) <= old.MAX_CLAUSES
    odd = old.run(chain, torch.from_numpy(z["odd_x"]).to(D)).cpu().numpy()
    return {"verdict": "recovered" if good else "missed", "steps": len(chain), "clauses": old.clauses(chain), "coverage": 1 - counts["nuncov"] / truth.size,
            "error": counts["nmiss"] / max(1, truth.size - counts["nuncov"]), "learning_agreement": agree, "counts": counts, "found_in": depth, "search_seconds": round(seconds, 1),
            "unusual_agreement": float((odd == z["odd_answer"]).mean()), "chain": [[k, sorted(s.items()) if k == "table" else s] for k, s in chain], "circuit": text}


def main():
    out, how, results = Path(sys.argv[1]), sys.argv[2], {}
    assert how in ("own", "other", "none", "answers")
    torch.cuda.set_per_process_memory_fraction(.47)                         # two searches share one card
    with ProcessPoolExecutor(min(5, os.cpu_count() or 1)) as pool, torch.no_grad():
        for path in sys.argv[3:]:
            r = results[Path(path).stem] = study(path, how, pool)
            shown = " > ".join("table" if k == "table" else str(s) for k, s in r["chain"])
            print(Path(path).stem, r["verdict"], *(f"{k}={r[k]:.4g}" for k in ("steps", "clauses", "error", "search_seconds")), r["found_in"], shown, flush=True)
            out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
