"""Do two additive word effects on the logits predict which word pairs break copying?

Protocol: docs/copy-additive-prereg.md. Shares are computed per position, then averaged like the AUCs.

usage: run_copy_additive.py HOST.npz OUT.json      (GPU)
"""
import json
from pathlib import Path
import sys

import numpy as np

LASTS = [p for p in range(10, 32) if p % 5 in (1, 2, 3)]
FOLD = (np.add.outer(np.arange(20), np.arange(20)) % 20 // 4).ravel()
ROW, COL = np.divmod(np.arange(400), 20)
TERMS = ("fixed gap", "current word on rival", "current word on copy", "copied word on rival", "copied word on itself")


def auc(score, positive):
    """Chance that a positive outranks a negative; ties count half."""
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    n = positive.sum()
    return float((ranks[positive].sum() - n * (n + 1) / 2) / (n * (~positive).sum()))


def baseline(misses):
    logit = lambda k, n: np.log((k + .5) / (n - k + .5))
    out = np.zeros(400)
    for f in range(5):
        train = FOLD != f
        w = np.bincount(ROW[train], misses[train], 20)
        c = np.bincount(COL[train], misses[train], 20)
        held = ~train
        out[held] = logit(w[ROW[held]], 6400) + logit(c[COL[held]], 6400)
    return out


def fit(y, train):
    """Least squares mu + alpha_w + beta_c with effects summing to zero. y: [400, tokens]."""
    code = np.vstack([np.eye(19), -np.ones(19)])
    design = np.hstack([np.ones((400, 1)), code[ROW], code[COL]])
    coef = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
    return coef[0], code @ coef[1:20], code @ coef[20:]


def analyse(means, seen, copy_index, misses):
    """One position. means, seen: [400, tokens]; copy_index: column of each of the 20 copy words."""
    target = copy_index[COL]
    risky = misses > 0
    margin, ceiling, terms, rival = np.zeros(400), np.zeros(400), np.zeros((400, 5)), np.zeros(400, int)
    guard_fires = np.zeros(400, bool)
    for f in range(5):
        train = FOLD != f
        keep = seen[train].any(0)
        keep[copy_index] = True
        columns = np.flatnonzero(keep)
        mu, alpha, beta = fit(means[:, columns], train)
        own = np.searchsorted(columns, target)

        def margins(table):
            other = table.copy()
            other[np.arange(400), own] = -np.inf
            best = other.argmax(1)
            return table[np.arange(400), own] - other.max(1), best

        a, b = alpha[ROW], beta[COL]
        guess, best = margins(mu + a + b)
        actual, _ = margins(means[:, columns])
        i = np.arange(400)
        parts = np.stack([mu[own] - mu[best], -a[i, best], a[i, own], -b[i, best], b[i, own]], 1)
        held = ~train
        margin[held], ceiling[held], terms[held], rival[held] = guess[held], actual[held], parts[held], columns[best[held]]
        worst = guess[train & risky].max() if (train & risky).any() else -np.inf
        guard_fires[held] = guess[held] > worst
    assert np.allclose(terms.sum(1), margin)
    gap = lambda v: v[~risky].mean(0) - v[risky].mean(0)
    often = misses >= 40
    two = lambda y, s: auc(-s, y) if 0 < y.sum() < 400 else None
    return {"risky": int(risky.sum()), "auc": two(risky, margin), "ceiling_auc": two(risky, ceiling),
            "baseline_auc": two(risky, -baseline(misses)), "auc_often": two(often, margin),
            "shares": (gap(terms) / gap(margin)).tolist(), "guard_pairs": int(guard_fires.sum()),
            "guard_misses": int(misses[guard_fires].sum())}, rival


def verdict(positions):
    """positions: {last: analyse() result}. Applies the preregistered table."""
    steps = {}
    for step in (1, 2, 3):
        group = [r for p, r in positions.items() if p % 5 == step and 10 <= r["risky"] <= 390]
        if len(group) >= 2:
            steps[step] = {k: float(np.mean([r[k] for r in group])) for k in ("auc", "ceiling_auc", "baseline_auc")}
            steps[step]["shares"] = np.mean([r["shares"] for r in group], 0).tolist()
    out = {"steps": steps}
    if len(steps) < 2:
        return {**out, "verdict": "inconclusive: too few steps"}
    mean = lambda k: float(np.mean([s[k] for s in steps.values()], 0)) if k != "shares" else \
        np.mean([s[k] for s in steps.values()], 0)
    error, ceiling, base = 1 - mean("auc"), 1 - mean("ceiling_auc"), 1 - mean("baseline_auc")
    out.update(error=error, ceiling_error=ceiling, baseline_error=base)
    if ceiling > base / 3:
        return {**out, "verdict": "inconclusive: ceiling too low"}
    halved = sum(1 - s["auc"] <= (1 - s["baseline_auc"]) / 2 for s in steps.values())
    if error <= base / 2 and halved >= 2:
        out["verdict"] = "additive"
        shares = mean("shares")
        top = int(shares.argmax())
        out["mean_shares"] = dict(zip(TERMS, shares.tolist()))
        out["largest_term"] = TERMS[top]
        out["rival_push_supported"] = top == 1 and sum(s["shares"][1] >= .5 for s in steps.values()) >= 2
    else:
        out["verdict"] = "not additive" if error >= base else "partial"
    return out


def pair_means(x, a):
    """Mean logits and top-five membership per pair at each position, on the tokens that ever reach a top five."""
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-14m", dtype=torch.float32,
                                                 attn_implementation="eager").cuda().eval()
    index = [np.unique(x[:, s], return_inverse=True)[1] for s in range(1, 5)]
    pair = np.stack([index[p % 5 - 1] * 20 + index[p % 5] for p in LASTS])
    head = model.get_output_embeddings()
    total = torch.zeros(len(LASTS), 400, head.weight.shape[0], device="cuda")
    seen = torch.zeros_like(total, dtype=torch.bool)
    changed = 0
    with torch.no_grad():
        for i in range(0, len(x), 200):
            hidden = model.gpt_neox(torch.from_numpy(x[i:i + 200]).long().cuda(), use_cache=False).last_hidden_state
            for k, last in enumerate(LASTS):
                logits = head(hidden[:, last])
                where = torch.from_numpy(pair[k, i:i + 200]).cuda()
                total[k].index_add_(0, where, logits)
                top = logits.topk(5, -1).indices
                seen[k, where[:, None].expand_as(top), top] = True
                changed += int((top[:, 0].cpu().numpy() != a[i:i + 200, last]).sum())
    for k, last in enumerate(LASTS):
        copies = np.unique(x[:, last % 5 + 1])
        use = seen[k].any(0)
        use[torch.from_numpy(copies).long().cuda()] = True
        tokens = torch.nonzero(use)[:, 0]
        misses = np.bincount(pair[k], a[:, last] != x[:, last % 5 + 1], 400).astype(int)
        yield (last, (total[k][:, tokens] / 400).double().cpu().numpy(), seen[k][:, tokens].cpu().numpy(),
               tokens.cpu().numpy(), copies, misses, pair[k])
    print("answers that differ from the stored ones:", changed)


def main():
    data = np.load(sys.argv[1])
    x, a = data["X"], data["A"]
    positions, matches = {}, []
    for last, means, seen, tokens, copies, misses, pair in pair_means(x, a):
        positions[last], rival = analyse(means, seen, np.searchsorted(tokens, copies), misses)
        wrong = a[:, last] != x[:, last % 5 + 1]
        for q in np.flatnonzero(misses):
            values, counts = np.unique(a[wrong & (pair == q), last], return_counts=True)
            matches.append(values[counts.argmax()] == tokens[rival[q]])
    result = {**verdict(positions), "rival_is_commonest_wrong_answer": float(np.mean(matches)), "positions": positions}
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
