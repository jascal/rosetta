"""Pilot: can the model's decision be rebuilt by adding up what each earlier token contributes on its own? usage: pilot.py OUT.json [CONTEXTS]

pythia-160m on wikitext-103 validation, even-numbered articles only (the odd ones stay unused). The target is the greedy answer with the whole context.
Absent tokens are masked out and positions are kept, so each contribution is the model's own answer to a small question:
  suffix k     the last k tokens: what a table of k-token contexts could hold at best, with unlimited data
  pairs w      last token alone, plus the change made by each of the w - 1 tokens before it, one at a time: facts about two tokens and a distance
  triples w    the same with all pairs of earlier tokens: facts about three tokens
  weighted     the same parts with one learned weight each, so that overlapping evidence is not counted twice (fitted on the half that sets the threshold);
               "suffixes" weighs the tables of 1 to k last tokens against each other, as a control with facts of the same size
Coverage is the share of contexts answered when the threshold on the margin, set on half of the articles at 5% disagreement, is applied to the other half.
"""
import json
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
from collect_natural_text import windows

W, SEEN, TARGET = 8, (4, 8), .05
count = int(sys.argv[2]) if len(sys.argv) > 2 else 12_000
x, article = windows("validation", 0)
x, article = x[article % 2 == 0], article[article % 2 == 0]
rng = np.random.default_rng(20261223)
row, end = rng.integers(0, len(x), count), rng.integers(W - 1, x.shape[1], count)
model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-160m", dtype=torch.float32).cuda().eval()

subsets = [()] + [(o,) for o in range(1, W)] + list(combinations(range(1, W), 2)) + [tuple(range(1, k)) for k in range(4, W + 1)]     # distances before the last token
index = {s: i for i, s in enumerate(subsets)}
present = torch.zeros(len(subsets), W + 1, dtype=torch.long)
present[:, 0] = present[:, W] = 1                                           # a start marker and the last token are always there
for i, s in enumerate(subsets):
    present[i, [W - o for o in s]] = 1
present = present.cuda()


def forms(q):
    """q: [subset, context, vocabulary] log-probabilities."""
    base = q[index[()]]
    for k in range(1, W + 1):
        yield f"suffix {k}", q[index[tuple(range(1, k))]]
    for w in SEEN:
        one = sum(q[index[(o,)]] - base for o in range(1, w))
        yield f"pairs {w}", base + one
        two = sum(q[index[p]] - q[index[p[:1]]] - q[index[p[1:]]] + base for p in combinations(range(1, w), 2))
        yield f"triples {w}", base + one + two


PARTS = {f"weighted suffixes {k}": [tuple(range(1, j)) for j in range(1, k + 1)] for k in (2, 3, 8)}
for w in SEEN:
    PARTS[f"weighted pairs {w}"] = [()] + [(o,) for o in range(1, w)]
    PARTS[f"weighted triples {w}"] = PARTS[f"weighted pairs {w}"] + list(combinations(range(1, w), 2))
hits, margins, sure, kept, begun = {}, {}, [], [], time.time()
with torch.no_grad():
    for b in range(0, count, 48):
        r, e = row[b:b + 48], end[b:b + 48]
        full = model(torch.from_numpy(x[r]).long().cuda()).logits[torch.arange(len(r)), torch.from_numpy(e).cuda()].float().softmax(-1)
        sure.append(full.amax(1).cpu())
        answer = full.argmax(1)
        ids = torch.from_numpy(np.stack([np.r_[0, x[i, j - W + 1:j + 1]] for i, j in zip(r, e)])).long().cuda()                         # 0 is the end-of-text token
        n = len(subsets)
        logits = model(ids.repeat(n, 1), attention_mask=present.repeat_interleave(len(r), 0), position_ids=torch.arange(W + 1).cuda().expand(n * len(r), -1), logits_to_keep=1).logits
        q = logits[:, -1].float().log_softmax(-1).view(n, len(r), -1)
        some = q.topk(8, 2).indices.transpose(0, 1).flatten(1)              # candidates: the best 8 of every part, repeats struck out below
        some = some.sort(1).values
        twice = torch.cat([torch.zeros_like(some[:, :1], dtype=torch.bool), some[:, 1:] == some[:, :-1]], 1)
        kept.append((q.gather(2, some.expand(n, -1, -1)).transpose(0, 1).half().cpu(), twice.cpu(), ((some == answer[:, None]) & ~twice).cpu()))
        for name, s in forms(q):
            top, which = s.topk(2, 1)
            hits.setdefault(name, []).append((which[:, 0] == answer).cpu())
            margins.setdefault(name, []).append((top[:, 0] - top[:, 1]).cpu())
parts, twice, right = (torch.cat(t).cuda() for t in zip(*kept))


def weigh(which, fit):
    """Scores of all contexts under weights fitted on some, by how likely they make the model's answer."""
    q = parts[:, [index[s] for s in which]].float()
    f = torch.from_numpy(fit).cuda() & right.any(1)
    w = torch.full((len(which),), 1 / len(which), device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")
    qf, tf, rf = q[f], twice[f], right[f].float().argmax(1)

    def loss():
        opt.zero_grad()
        v = torch.nn.functional.cross_entropy(torch.einsum("npv,p->nv", qf, w).masked_fill(tf, -1e9), rf)
        v.backward()
        return v
    opt.step(loss)
    with torch.no_grad():
        top, i = torch.einsum("npv,p->nv", q, w).masked_fill(twice, -1e9).topk(2, 1)
        return right.gather(1, i[:, :1])[:, 0].cpu().numpy(), (top[:, 0] - top[:, 1]).cpu().numpy(), w.tolist()


sure, half = torch.cat(sure).numpy(), (article[row] // 2) % 2 == 0
out = {}
for name in list(hits) + list(PARTS):
    cover, wrong, held = [], [], np.zeros(count, bool)
    if name in hits:
        h, m = torch.cat(hits[name]).numpy(), torch.cat(margins[name]).numpy()
    for fit in (half, ~half):
        if name in PARTS:
            h, m, _ = weigh(PARTS[name], fit)
        held[~fit] = h[~fit]
        order = np.argsort(-m[fit])
        good = np.nonzero(np.cumsum(~h[fit][order]) <= TARGET * np.arange(1, fit.sum() + 1))[0]
        cut = m[fit][order][good[-1]] if len(good) else np.inf
        said = m[~fit] >= cut
        cover.append(said.mean())
        wrong.append((~h[~fit][said]).mean() if said.any() else 0)
    out[name] = {"agreement": held.mean(), "agreement_when_sure": held[sure >= .8].mean(), "coverage": np.mean(cover), "disagreement": np.mean(wrong)}
    print(f"{name:20s}", " ".join(f"{k} {100 * v:.1f}" for k, v in out[name].items()), flush=True)
print(f"contexts {count}, sure on {100 * (sure >= .8).mean():.1f}%, {time.time() - begun:.0f}s")
Path(sys.argv[1]).write_text(json.dumps({k: {a: float(b) for a, b in v.items()} for k, v in out.items()}) + "\n")
