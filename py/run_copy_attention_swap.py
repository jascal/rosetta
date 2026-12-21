"""Swap last-position attention weights and/or earlier values between contexts that copy the same word.

Protocol: docs/copy-attention-prereg.md. "Own" weights and values are the recipient's unpatched ones, held fixed, so the
four arms form a clean two-by-two. Only the last position is recomputed; earlier positions cannot depend on it.

usage: run_copy_attention_swap.py {check|run} OUT_DIR      (GPU)
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM

HOST = Path(__file__).resolve().parents[1] / "reference/benchmarks/pythia14m_exhaustive_copy/host.npz"
ARMS = {"where": (1, 0), "what": (0, 1), "both": (1, 1)}
LASTS = [p for p in range(10, 32) if p % 5 in (1, 2, 3)]
SEEDS = (0, 1, 2)


class Host:
    def __init__(self):
        self.model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-14m", dtype=torch.float32,
                                                          attn_implementation="eager").cuda().eval()
        self.core = self.model.gpt_neox
        cfg = self.model.config
        assert cfg.use_parallel_residual
        self.heads, self.size = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
        self.qkv = {}
        for i, layer in enumerate(self.core.layers):
            layer.attention.query_key_value.register_forward_hook(lambda m, a, out, i=i: self.qkv.__setitem__(i, out))

    def values(self, qkv):
        return qkv.view(*qkv.shape[:-1], self.heads, 3 * self.size)[..., 2 * self.size:]

    def cache(self, tokens):
        """Per layer: last-position weights [batch, head, pos] and values [batch, pos, head, size]."""
        out = self.core(torch.from_numpy(tokens).long().cuda(), output_attentions=True, use_cache=False)
        weights = torch.stack([a[:, :, -1] for a in out.attentions])
        values = torch.stack([self.values(self.qkv[i]) for i in range(len(self.core.layers))])
        return weights, values

    def last(self, tokens, weights, values):
        """Rerun the last position with the given weights and earlier values; its own value stays live."""
        x = self.core.embed_in(torch.from_numpy(tokens[:, -1]).long().cuda())
        for i, layer in enumerate(self.core.layers):
            own = self.values(layer.attention.query_key_value(layer.input_layernorm(x)))
            mix = torch.einsum("bhp,bphd->bhd", weights[i][..., :-1], values[i][:, :-1]) + weights[i][..., -1:] * own
            x = x + layer.attention.dense(mix.flatten(1)) + layer.mlp(layer.post_attention_layernorm(x))
        return self.model.get_output_embeddings()(self.core.final_layer_norm(x))


def blend(own, donor, arm, layers=slice(None)):
    out = []
    for mine, theirs, use in zip(own, donor, ARMS[arm]):
        mine = mine.clone()
        if use:
            mine[layers] = theirs[layers]
        out.append(mine)
    return out


def draw(rng, recipients, pool, current):
    """One pool member per recipient with a different current word; -1 where none exists."""
    donors = np.full(len(recipients), -1)
    for w in np.unique(current[recipients]):
        mine = np.flatnonzero(current[recipients] == w)
        options = pool[current[pool] != w]
        if len(options):
            donors[mine] = rng.choice(options, len(mine))
    return donors


def plan(x, a):
    """Rows (direction, last, recipient, copied word, success donors x3, failed donors x3)."""
    rows = []
    for last in LASTS:
        current, copied = x[:, last % 5], x[:, last % 5 + 1]
        missed = a[:, last] != copied
        for word in np.unique(copied[missed]):
            bad, good = np.flatnonzero(missed & (copied == word)), np.flatnonzero(~missed & (copied == word))
            rng = np.random.default_rng([last, int(word)])
            s = np.stack([draw(np.random.default_rng([k, last, int(word), 0]), bad, good, current) for k in SEEDS], 1)
            f = np.stack([draw(np.random.default_rng([k, last, int(word), 1]), bad, bad, current) for k in SEEDS], 1)
            rows += [(0, last, r, word, *s[i], *f[i]) for i, r in enumerate(bad)]
            back = rng.choice(good, min(len(good), len(bad)), replace=False)
            g = np.stack([draw(np.random.default_rng([k, last, int(word), 2]), back, bad, current) for k in SEEDS], 1)
            rows += [(1, last, r, word, *([-1] * 3), *g[i]) for i, r in enumerate(back)]
    return np.array(rows)


def batches(rows, size=1500):
    for last in LASTS:
        group = rows[rows[:, 1] == last]
        for i in range(0, len(group), size):
            yield last, group[i:i + size]


@torch.no_grad()
def check(host, x, a, m, rows, out):
    worst, wrong, n, selfworst = 0., 0, 0, 0.
    for last, group in batches(rows):
        ids = group[:, 2]
        tokens = x[ids, :last + 1]
        own = host.cache(tokens)
        logits = host.last(tokens, *own)
        true = host.model(torch.from_numpy(tokens).long().cuda(), logits_to_keep=1).logits[:, -1]
        worst = max(worst, float((logits - true).abs().max()))
        clear = m[ids, last] >= .01
        wrong += int(((logits.argmax(-1).cpu().numpy() != a[ids, last]) & clear).sum())
        n += len(ids)
        if last == LASTS[0]:
            again = host.last(tokens[:100], *blend([t[:, :100] for t in own], host.cache(tokens[:100]), "both"))
            selfworst = float((again - logits[:100]).abs().max())
    missed = rows[rows[:, 0] == 0]
    share = float((missed[:, 4:] >= 0).all(1).mean())
    result = {"contexts": n, "identity_max_logit_error": worst, "identity_wrong_answers": wrong,
              "self_donor_max_logit_error": selfworst, "missed": len(missed), "share_with_both_donors": share,
              "pass": worst <= .01 and wrong == 0 and selfworst <= .01 and share >= .8}
    (out / "check.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
    return result["pass"]


@torch.no_grad()
def collect(host, x, rows):
    """copied[row, donor type (success, failed), seed, arm], per-layer results for seed 0, attention on correct copies."""
    rows = rows[(rows[:, 7:] >= 0).all(1) & ((rows[:, 0] == 1) | (rows[:, 4:7] >= 0).all(1))]
    order = np.concatenate([np.flatnonzero(rows[:, 1] == p) for p in LASTS])
    rows = rows[order]
    hit = np.zeros((len(rows), 2, 3, 3), bool)
    layered = np.zeros((len(rows), 2, 6), bool)
    looked = np.zeros((len(rows), 6, 4), np.float32)
    at = 0
    for last, group in batches(rows):
        here = slice(at, at + len(group))
        at += len(group)
        tokens = x[group[:, 2], :last + 1]
        word = torch.from_numpy(group[:, 3]).cuda()
        own = host.cache(tokens)
        sources = list(range(last - 4, 0, -5))
        looked[here] = own[0][..., sources].sum(-1).permute(1, 0, 2).cpu()
        for kind in (0, 1):
            if group[0, 0] == group[-1, 0] == 1 and kind == 0:
                continue
            for k in SEEDS:
                donor_ids = group[:, 4 + 3 * kind + k]
                donor = host.cache(x[np.maximum(donor_ids, 0), :last + 1])
                for j, arm in enumerate(ARMS):
                    hit[here, kind, k, j] = (host.last(tokens, *blend(own, donor, arm)).argmax(-1) == word).cpu()
                if kind == 0 and k == 0:
                    for j, arm in enumerate(("where", "what")):
                        for layer in range(6):
                            layered[here, j, layer] = (host.last(tokens, *blend(own, donor, arm, layer)).argmax(-1)
                                                       == word).cpu()
    return rows, hit, layered, looked


def label(w, t, b):
    if b < .5:
        return "not attention"
    if w >= .5 and w >= 2 * t:
        return "wrong place"
    if t >= .5 and t >= 2 * w:
        return "weak signal"
    if w < b / 2 and t < b / 2:
        return "needs both"
    return "mixed"


def rate(values, keys=None):
    """Mean over contexts, or over keys with each key equal."""
    if keys is None:
        return values.mean(0)
    _, inverse = np.unique(keys, return_inverse=True)
    counts = np.bincount(inverse)
    return np.stack([np.bincount(inverse, v) / counts for v in values.T], 1).mean(0)


def judge(rows, hit):
    step, key = rows[:, 1] % 5, (rows[:, 1] % 5) * 100_000 + rows[:, 3]
    missed, reverse = rows[:, 0] == 0, rows[:, 0] == 1
    score = hit.mean(2)                                            # average over seeds: [row, donor type, arm]

    def summary(mask, equal_words):
        k = key[mask] if equal_words else None
        good, bad = rate(score[mask, 0], k), rate(score[mask, 1], k)
        net = good - bad
        return {"repair": good.tolist(), "failed_donor": bad.tolist(), "net": net.tolist(), "label": label(*net)}

    result = {"arms": list(ARMS), "recipients": int(missed.sum()), "reverse_recipients": int(reverse.sum())}
    result["contexts_equal"], result["words_equal"] = summary(missed, False), summary(missed, True)
    result["steps"] = {int(s): {"n": int((missed & (step == s)).sum()), "contexts_equal": summary(missed & (step == s), False),
                                "words_equal": summary(missed & (step == s), True)} for s in (1, 2, 3)}
    result["break_rate"] = {"contexts_equal": (1 - rate(score[reverse, 1])).tolist(),
                            "words_equal": (1 - rate(score[reverse, 1], key[reverse])).tolist()}
    name = result["contexts_equal"]["label"]
    conditions = {"weightings_agree": name == result["words_equal"]["label"],
                  "two_steps_agree": sum(s["contexts_equal"]["label"] == name for s in result["steps"].values()) >= 2}
    if name in ("wrong place", "weak signal"):
        w, t = result["break_rate"]["contexts_equal"][:2]
        conditions["reverse_agrees"] = (w > t) == (name == "wrong place") and w != t
    result["conditions"] = conditions
    result["verdict"] = name if all(conditions.values()) else "mixed"
    return result


def main():
    phase, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(HOST)
    x, a, m = data["X"], data["A"], data["M"]
    rows = plan(x, a)
    host = Host()
    if phase == "check":
        check(host, x, a, m, rows, out)
        return
    if not json.loads((out / "check.json").read_text())["pass"]:
        raise SystemExit("checks failed: stop")
    rows, hit, layered, looked = collect(host, x, rows)
    np.savez_compressed(out / "swaps.npz", rows=rows.astype(np.int32), hit=hit, layered=layered,
                        looked=looked.astype(np.float16))
    result = judge(rows, hit)
    missed = rows[:, 0] == 0
    wide = missed & (m[rows[:, 2], rows[:, 1]] > np.median(m[rows[missed, 2], rows[missed, 1]]))
    result["reported"] = {
        "wide_margin": {"n": int(wide.sum()), "repair": hit[wide, 0].mean((0, 1)).tolist(),
                        "failed_donor": hit[wide, 1].mean((0, 1)).tolist()},
        "single_layer_repair": {"where": layered[missed, 0].mean(0).tolist(), "what": layered[missed, 1].mean(0).tolist()},
        "attention_on_copies_missed": looked[missed].mean(0).round(3).tolist(),
        "attention_on_copies_correct": looked[~missed].mean(0).round(3).tolist()}
    (out / "verdict.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
