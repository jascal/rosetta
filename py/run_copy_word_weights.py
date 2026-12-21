"""Weights-only prediction of which words break copying. Protocol: docs/copy-word-weights-prereg.md.

usage: run_copy_word_weights.py {develop|sweep|judge} STUDY_DIR
develop: score the development words, choose one score per role, freeze the fresh words' scores.
sweep:   run the host on the fresh domain (GPU); refuses to run without the freeze.
judge:   apply the preregistered verdict.
"""
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
MODEL = "EleutherAI/pythia-14m"
PREREG = ROOT / "docs/copy-word-weights-prereg.md"
DEV = ROOT / "reference/benchmarks/pythia14m_exhaustive_copy/host.npz"
STEPS = ((1, "name-colour"), (2, "colour-animal"), (3, "animal-place"))
CANDIDATES = {"current": ("margin0", "margin1"), "copied": ("margin0", "margin1", "unembedding")}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weights():
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()


def scores(model, slots):
    """slots: four sorted lists of token ids. Returns {role: {score: 3 x 20}} and the maximising tokens."""
    import torch
    with torch.no_grad():
        core, unembed = model.gpt_neox, model.get_output_embeddings().weight
        out = {r: {s: [] for s in names} for r, names in CANDIDATES.items()}
        rivals = []
        centred = unembed - unembed.mean(0)
        for step in range(3):
            now, nxt = torch.tensor(slots[step]), torch.tensor(slots[step + 1])
            e = core.embed_in.weight[now]
            layer = core.layers[0]
            for name, x in (("margin0", e), ("margin1", e + layer.mlp(layer.post_attention_layernorm(e)))):
                direct = core.final_layer_norm(x) @ unembed.T
                top, where = direct.topk(2, -1)
                target = direct[:, nxt]
                best_is_target = where[:, :1] == nxt[None]
                margin = target - torch.where(best_is_target, top[:, 1:], top[:, :1])
                out["current"][name].append((-margin.mean(1)).tolist())
                out["copied"][name].append((-margin.mean(0)).tolist())
                rivals.append({"step": step, "score": name, "top_token_per_current_word": where[:, 0].tolist()})
            u = centred[nxt]
            dots = u @ centred.T
            own = dots[torch.arange(len(nxt)), nxt].clone()
            dots[torch.arange(len(nxt)), nxt] = -torch.inf
            best, where = dots.max(-1)
            out["copied"]["unembedding"].append((best / own).tolist())
            rivals.append({"step": step, "score": "unembedding", "top_token_per_copied_word": where.tolist()})
    return out, rivals


def miss_table(path):
    """miss[step, current word, copied word]: miss rate over blocks 3 to 7, words in ascending token id."""
    data = np.load(path)
    x, a = data["X"], data["A"]
    slots = [np.unique(x[:, s]).tolist() for s in range(1, 5)]
    table = np.zeros((3, 20, 20))
    for step, _ in STEPS:
        lasts = [p for p in range(10, 32) if p % 5 == step]
        target = x[:, step + 1]
        miss = np.mean([a[:, p] != target for p in lasts], axis=0)
        i, j = np.searchsorted(slots[step - 1], x[:, step]), np.searchsorted(slots[step], target)
        table[step - 1] = np.bincount(i * 20 + j, miss, 400).reshape(20, 20) / 400
    return table, slots


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def rates(table):
    return {"current": table.mean(2), "copied": table.mean(1)}


def token_ids(slots):
    return {"current": np.array(slots[:3], float), "copied": np.array(slots[1:], float)}


def develop(out):
    from transformers import AutoTokenizer
    if (out / "frozen.json").exists():
        raise SystemExit("already frozen")
    out.mkdir(parents=True, exist_ok=True)
    table, slots = miss_table(DEV)
    model = weights()
    dev, _ = scores(model, slots)
    rate, ids = rates(table), token_ids(slots)
    report, chosen = {}, {}
    for role, names in CANDIDATES.items():
        per = {s: [spearman(dev[role][s][k], rate[role][k]) for k in range(3)] for s in names}
        base = [spearman(ids[role][k], rate[role][k]) for k in range(3)]
        best = max(names, key=lambda s: np.mean(per[s]))
        report[role] = {"per_step": per, "mean": {s: float(np.mean(v)) for s, v in per.items()},
                        "token_id_per_step": base, "token_id_mean": float(np.mean(base))}
        chosen[role] = {"score": best, "continues": float(np.mean(per[best])) >= .3,
                        "token_id_sign": 1 if np.mean(base) >= 0 else -1}
    tok = AutoTokenizer.from_pretrained(MODEL)
    words = dict(re.findall(r"^- (name|colour|animal|place): (.*)$", PREREG.read_text(), re.M))
    fresh = [sorted(tok.encode(" " + w)[0] for w in words[k].split()) for k in ("name", "colour", "animal", "place")]
    assert all(len(set(s)) == 20 for s in fresh) and not set(sum(fresh, [])) & set(sum(slots, []))
    fresh_scores, rivals = scores(model, fresh)
    (out / "frozen.json").write_text(json.dumps({
        "development": report, "chosen": chosen, "fresh_slots": fresh, "fresh_scores": fresh_scores,
        "fresh_rivals": rivals, "sha256": {"prereg": sha(PREREG), "script": sha(__file__), "development_host": sha(DEV)}},
        indent=1) + "\n")
    print(json.dumps({"development": report, "chosen": chosen}, indent=1))


def sweep(out):
    import torch
    frozen = json.loads((out / "frozen.json").read_text())
    assert frozen["sha256"]["script"] == sha(__file__) and frozen["sha256"]["prereg"] == sha(PREREG)
    separator = int(np.load(DEV)["X"][0, 0])
    x = np.array([([separator, *c] * 7)[:32] for c in itertools.product(*frozen["fresh_slots"])], np.int32)
    answers, margins = np.zeros_like(x), np.zeros(x.shape, np.float32)
    model = weights().cuda()
    with torch.no_grad():
        for i in range(0, len(x), 250):
            top, where = model(torch.from_numpy(x[i:i + 250]).long().cuda()).logits.topk(2, -1)
            answers[i:i + 250] = where[..., 0].cpu()
            margins[i:i + 250] = (top[..., 0] - top[..., 1]).cpu()
    np.savez_compressed(out / "fresh_host.npz", X=x, A=answers, M=margins.astype(np.float16))


def judge(out):
    frozen = json.loads((out / "frozen.json").read_text())
    assert frozen["sha256"]["script"] == sha(__file__) and frozen["sha256"]["prereg"] == sha(PREREG)
    table, slots = miss_table(out / "fresh_host.npz")
    assert slots == frozen["fresh_slots"]
    rate, ids = rates(table), token_ids(slots)
    overall = float(table.mean())
    result = {"copy_miss_rate": overall, "miss_rate_per_step": table.mean((1, 2)).tolist(),
              "valid_miss_rate": .001 <= overall <= .2, "roles": {}}
    rng = np.random.default_rng(0)
    allowed, base_allowed = {}, {}
    for role in CANDIDATES:
        pick = frozen["chosen"][role]
        score = np.array(frozen["fresh_scores"][role][pick["score"]])
        base = pick["token_id_sign"] * ids[role]
        groups = [k for k in range(3) if (rate[role][k] > 0).sum() >= 10]
        mean = lambda s: float(np.mean([spearman(s[k], rate[role][k]) for k in groups]))
        rho, rho_base = mean(score), mean(base)
        null = np.array([mean(np.array([rng.permutation(s) for s in score])) for _ in range(10_000)])
        p = float((1 + (null >= rho).sum()) / 10_001)
        if not result["valid_miss_rate"] or len(groups) < 2:
            verdict = "inconclusive"
        elif not pick["continues"]:
            verdict = "fail"
        elif rho < .3 or rho <= rho_base:
            verdict = "fail"
        else:
            verdict = "pass" if rho >= .6 and p < .01 and rho >= rho_base + .1 else "partial"
        result["roles"][role] = {
            "score": pick["score"], "verdict": verdict, "mean_spearman": rho, "p": p, "token_id_spearman": rho_base,
            "per_step": [spearman(score[k], rate[role][k]) for k in range(3)], "counted_groups": groups}
        rank = lambda s: np.argsort(np.argsort(s, axis=1, kind="stable"), axis=1) < 10
        allowed[role], base_allowed[role] = rank(score), rank(base)
    cell = lambda a: a["current"][:, :, None] & a["copied"][:, None, :]
    guard, base = float(table[cell(allowed)].mean()), float(table[cell(base_allowed)].mean())
    result["guard"] = {"miss_rate": guard, "ratio_to_copying": guard / overall, "token_id_ratio": base / overall,
                       "coverage": .25, "pass": guard <= overall / 4}
    verdicts = [r["verdict"] for r in result["roles"].values()]
    result["overall"] = ("inconclusive" if "inconclusive" in verdicts else
                         "pass" if verdicts == ["pass"] * 2 and result["guard"]["pass"] else
                         "closed" if verdicts == ["fail"] * 2 else "partial")
    (out / "verdict.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    {"develop": develop, "sweep": sweep, "judge": judge}[sys.argv[1]](Path(sys.argv[2]))
