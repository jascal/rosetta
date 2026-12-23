"""Is the search, or the lack of any regularity, behind the stall? usage: diagnose_search.py planted|budget|learned OUT.json [TASK_DIR]

planted: random chains, disturbed, against what the search finds. budget: the search with four times as many partial results carried (needs the task files).
learned: a small network predicts the model's answers from the digits (TASK_DIR has moreNN.npz).
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import compose_program as old
import search_imperfect_rules as rules

D, N, V, LEARN = rules.D, rules.N, rules.V, rules.LEARN


def planted():
    rng, out = np.random.default_rng([20261223, 8]), {}
    x = torch.from_numpy(rng.integers(0, V, (2400, N)).astype(np.int8)).to(D)

    def draw(moves):
        while True:
            chain = [old.move_name(int(m)) for m in rng.integers(0, rules.SIZE, moves)]
            y, shorter = old.run(chain, x), old.run(chain[:-1], x)
            if y.flatten().long().bincount(minlength=V).max() < .7 * y.numel() and (y != shorter).float().mean() > .1:
                return chain, y

    for i in range(24):
        chain, y = draw(3 + i % 2)
        _, other = draw(3)
        told = torch.where(torch.from_numpy(rng.random(len(x)) < .27).to(D)[:, None], other, y)
        found, _ = rules.Search(x[:LEARN], told[:LEARN], rules.guide_for("", "answers", x, told)).go()
        got = old.run(found, x)
        same = lambda a, b: float((a == b)[LEARN:].float().mean())
        yield f"{i:02d}", {"moves": 3 + i % 2, "planted": same(y, told), "found": same(got, told), "found_against_planted": same(got, y), "chain": str(chain), "rule": str(found)}


def budget():
    rules.CARRIED = 12_000, 12_000
    for i in range(0, 60, 5):
        z = np.load(Path(sys.argv[3]) / f"task{i:02d}.npz")
        x, y = (torch.from_numpy(z[k]).to(D) for k in ("x", "answer"))
        found, _ = rules.Search(x[:LEARN], y[:LEARN], rules.guide_for("", "answers", x, y)).go()
        yield f"{i:02d}", {"found": float((old.run(found, x) == y)[LEARN:].float().mean()), "rule": str(found)}


class Predictor(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        self.digit, self.place = nn.Embedding(V, width), nn.Parameter(torch.randn(N, width) * .02)
        layer = nn.TransformerEncoderLayer(width, 6, 4 * width, .1, "gelu", batch_first=True, norm_first=True)
        self.body, self.out = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False), nn.Linear(width, V)

    def forward(self, x):
        return self.out(self.body(self.digit(x) + self.place))


def learned():
    """Judged on the 800 sequences the rules were judged on. 10% of the others decide when to stop."""
    past = np.load(old.ROOT / "reference/benchmarks/language_model_states/answers.npz")
    for i in range(0, 60, 5):
        z = np.load(Path(sys.argv[3]) / f"more{i:02d}.npz")
        x, y = (torch.from_numpy(z[k]).long().to(D) for k in ("x", "answer"))
        ox, oy = (torch.from_numpy(a).long().to(D) for a in (past["x"], past["answers"][i]))
        x, y, tx, ty, r = torch.cat([ox[:LEARN], x]), torch.cat([oy[:LEARN], y]), ox[LEARN:], oy[LEARN:], {}
        for size, steps in ((1_600, 1000), (4_000, 2000), (9_600, 3000)):
            torch.manual_seed(0)
            hold = size // 10
            fit, m = size - hold, Predictor().to(D)
            opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05)
            plan, best = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps), (-1., 0.)
            for k in range(steps):
                b = torch.randint(0, fit, (256,), device=D)
                with torch.autocast(D, torch.bfloat16):
                    loss = F.cross_entropy(m(x[b]).flatten(0, 1).float(), y[b].flatten())
                opt.zero_grad()
                loss.backward()
                opt.step()
                plan.step()
                if k % 100 == 99:
                    m.eval()
                    with torch.no_grad():
                        hit = lambda a, b: float((m(a).argmax(-1) == b).float().mean())
                        best = max(best, (hit(x[fit:size], y[fit:size]), hit(tx, ty)))
                    m.train()
            r[size] = best[1]
        yield f"{i:02d}", r


if __name__ == "__main__":
    results, begun = {}, time.time()
    for name, r in {"planted": planted, "budget": budget, "learned": learned}[sys.argv[1]]():
        results[name] = r
        print(name, f"{time.time() - begun:.0f}s", {k: v for k, v in r.items() if k not in ("chain", "rule")}, flush=True)
        Path(sys.argv[2]).write_text(json.dumps(results) + "\n")
