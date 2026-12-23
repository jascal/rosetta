"""Find the short rule that agrees best with a language model that follows no rule exactly. usage: search_imperfect_rules.py OUT.json GUIDE TASK.npz...

GUIDE: own (the model's internal states during this task), other (its states during the next task: same inputs, wrong task), answers (its answers, scored
like states), both (own and answers) or none (random order). Rules are the chains of compose_program.py. All versions try every rule of two steps and a value table; the guide only
decides which two- and three-step results are carried further. The rule is chosen on the learning sequences; dl/equiv.dl counts its misses on the others.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import compose_program as old
import recover_long_programs as long

D, N, V, SIZE = old.D, old.N, old.V, long.SIZE
LEARN, PROBE, SCREEN = 1600, 192, 64                                        # sequences: to choose the rule, to rank results, to compare rules quickly
KEPT, CARRIED, FINALISTS, PRICE = 60_000, (3_000, 3_000), 250, .0005        # results kept per layer; carried on after two and three steps; compared in full; cost of a step


class Search(long.Search):
    def __init__(self, x, y, guide=None, seed=0):
        self.x, self.y, self.xp, self.xm, self.ym = x, y, x[:PROBE], x[:SCREEN], y[:SCREEN]
        self.guide, self.random = guide, torch.Generator(D).manual_seed(seed)
        self.best, self.history = (-1., 0., []), []

    def screen(self, streams, name):
        """Compare streams [k, SCREEN, place], as they are and through the best value table, then the FINALISTS on all learning sequences."""
        direct = (streams != self.ym).flatten(1).sum(1)
        table = old.table_misses(streams, self.ym) + V                      # a table is fitted: it has to win by a little
        self.finals([(direct, lambda i: name(i)), (table, lambda i: old.with_table(name(i), None, self.x, self.y))])

    def finals(self, lists):
        for misses, build in lists:
            for i in misses.topk(min(FINALISTS // len(lists), len(misses)), largest=False).indices.tolist():
                chain = build(i)
                agree = float((old.run(chain, self.x) == self.y).float().mean())
                value = agree - PRICE * len(chain)
                if value > self.best[0]:
                    self.best = value, agree, chain

    def one_more(self, streams, name):
        """Any further step, as it is or through a value table, after each stream."""
        top = [[], []]
        for i in range(0, len(streams), 40):
            t = self.children(streams[i:i + 40, :SCREEN], self.xm).flatten(0, 1)
            for out, m in zip(top, ((t != self.ym).flatten(1).sum(1), old.table_misses(t, self.ym))):
                v, k = m.topk(min(FINALISTS, len(m)), largest=False)
                out.append(torch.stack([v.long(), i * SIZE + k], 1))
        spell = lambda c: name(int(c) // SIZE) + [old.move_name(int(c) % SIZE)]
        (a, ca), (b, cb) = (torch.cat(t).unbind(1) for t in top)
        self.finals([(a, lambda i: spell(ca[i])), (b, lambda i: old.with_table(spell(cb[i]), None, self.x, self.y))])

    def go(self):
        long.KEPT = KEPT
        start = long.Names(None, None, None)
        self.screen(self.xp[None, :SCREEN], start)
        layer, name, seen = self.xp[None], start, self.hashed(self.xp[None])
        for steps, carried in ((1, 0), (2, CARRIED[0]), (3, CARRIED[1])):
            layer, parent, move, seen = self.grow(layer, seen)
            name = long.Names(name, parent, move)
            if steps == 1:
                self.one_more(layer, name)                                  # every two-step rule, the same for all versions
            else:
                self.screen(layer[:, :SCREEN], name)
                layer = layer[:carried]
                self.one_more(layer, name)
            self.history.append(round(self.best[1], 5))
        return self.best[2], self.best[1]


PARTS = 9, 10, 11                                                           # layers 12, 16 and 20 of 28, where each answer is about to be written


def guide_for(path, how, x, y):
    if how == "none":
        return None
    if how == "answers":
        return long.Guide(x[:PROBE], [F.one_hot(y[:PROBE].flatten().long(), V).float()])
    path = Path(path)
    if how == "other":
        i, count = int(re.search(r"(\d+)$", path.stem)[1]), len(list(path.parent.glob("task??.npz")))
        path = path.parent / f"task{(i + 1) % count:02d}.npz"
    parts = torch.from_numpy(np.load(path)["states"]).float().to(D).split(48, 1)
    parts = [parts[i] for i in PARTS]
    if how == "both":
        parts.append(F.one_hot(y[:PROBE].flatten().long(), V).float())
    return long.Guide(x[:PROBE], parts)


def study(path, how, pool):
    begun, z = time.time(), np.load(path)
    x, y = (torch.from_numpy(z[k]).to(D) for k in ("x", "answer"))
    s = Search(x[:LEARN], y[:LEARN], guide_for(path, how, x, y))
    chain, agree = s.go()
    seconds = time.time() - begun
    got, truth, sure = old.run(chain, x)[LEARN:].cpu().numpy(), z["answer"][LEARN:], z["confidence"][LEARN:] > .5
    text = old.circuit(chain)
    parts = list(pool.map(old.judge, [(text, a, b) for a, b in zip(np.array_split(z["x"][LEARN:], 8), np.array_split(truth, 8))]))
    counts = {k: sum(p[k] for p in parts) for k in old.KEYS}
    assert counts["nmiss"] == int(((got >= 0) & (got != truth)).sum()) and counts["nuncov"] == int((got < 0).sum())
    return {"agreement": 1 - (counts["nmiss"] + counts["nuncov"]) / counts["ndomain"], "confident_agreement": float((got == truth)[sure].mean()),
            "learning_agreement": agree, "by_depth": s.history, "steps": len(chain), "clauses": old.clauses(chain), "counts": counts, "search_seconds": round(seconds, 1),
            "chain": [[k, sorted(v.items()) if k == "table" else v] for k, v in chain], "circuit": text}


def main():
    out, how, results = Path(sys.argv[1]), sys.argv[2], {}
    assert how in ("own", "answers", "both", "other", "none")
    with ProcessPoolExecutor(4) as pool, torch.no_grad():
        for path in sys.argv[3:]:
            r = results[Path(path).stem] = study(path, how, pool)
            print(how, Path(path).stem, f"agreement {r['agreement']:.4f} by depth", *r["by_depth"], f"{r['search_seconds']}s",
                  " > ".join("table" if k == "table" else str(v) for k, v in r["chain"]), flush=True)
            out.write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
