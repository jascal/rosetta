"""Number-sequence test. Protocol: docs/number-sequence-prereg.md.

usage: run_number_sequence.py collect HOST.npz        (GPU; needs torch and transformers)
       run_number_sequence.py judge   HOST.npz OUT.json
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL, TOP = "EleutherAI/pythia-1.4b", 557
KEYS = ("ndomain", "nmiss", "nuncov", "nmissing", "ninvalid")


def contexts():
    """(terms, step, start) for every sequence whose terms and next value lie in 0..557."""
    return np.array([(k, s, a) for k in (4, 5, 6) for s in range(-10, 11) if s
                     for a in range(TOP + 1) if 0 <= a + k * s <= TOP])


def collect(out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    number = [tok(f" {v}")["input_ids"] for v in range(TOP + 1)]
    assert all(len(t) == 1 for t in number)
    number = np.array(number)[:, 0]
    comma, = tok(",")["input_ids"]
    c = contexts()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda().eval()
    answer, prob = np.zeros(len(c), np.int64), np.zeros(len(c), np.float32)
    for k in (4, 5, 6):
        rows = np.flatnonzero(c[:, 0] == k)
        x = np.full((len(rows), 2 * k), comma)
        x[:, ::2] = number[c[rows, 2, None] + c[rows, 1, None] * np.arange(k)]
        for r, row in zip(x[::997], c[rows][::997]):
            text = ",".join(f" {row[2] + i * row[1]}" for i in range(k)) + ","
            assert tok(text)["input_ids"] == r.tolist(), text
        with torch.no_grad():
            for i in range(0, len(rows), 128):
                p, a = model(torch.from_numpy(x[i:i + 128]).cuda(), logits_to_keep=1).logits[:, -1].softmax(-1).max(-1)
                answer[rows[i:i + 128]], prob[rows[i:i + 128]] = a.cpu().numpy(), p.cpu().numpy()
    np.savez_compressed(out, contexts=c, answer=answer, prob=prob, number=number, comma=comma)


def verdict(job):
    """Counts from equiv.dl on the given contexts, plus which ones mismatch."""
    from certificate import check
    c, answer, number, comma = job
    tok = []
    for i, (k, s, a) in enumerate(c.tolist()):
        for j in range(k):
            tok.append(f"{i}\t{2 * j}\t{number[a + j * s]}\n{i}\t{2 * j + 1}\t{comma}\n")
    r = check(ROOT / "dl/equiv.dl", ROOT / "dl/number_sequence.dl",
              {"tok": "".join(tok), "ref": "".join(f"{i}\t{t}\n" for i, t in enumerate(answer.tolist())),
               "domain": "".join(f"{i}\n" for i in range(len(c))),
               "number": "".join(f"{t}\t{v}\n" for v, t in enumerate(number.tolist()))}, {k: int for k in KEYS})
    if "error" in r:
        raise SystemExit(str(r)[:500])
    bad = np.zeros(len(c), bool)
    bad[[int(x[0]) for x in r["relations"]["mismatch"]]] = True
    return {k: r[k] for k in KEYS} | {"certified": r["certified"]}, bad


def decide(deciding, confident_by_step):
    """The registered rule. confident_by_step: {step: (contexts, mismatches)} without step 1."""
    n, miss = deciding
    big = {s: m / c for s, (c, m) in confident_by_step.items() if c >= 100}
    if n < 1000 or len(big) < 3:
        return "not testable"
    if miss / n > .05:
        return "fail"
    return "pass" if miss / n <= .01 and max(big.values()) <= .05 else "mixed"


def judge(host, out):
    z = np.load(host)
    c, answer, prob, number, comma = (z[k] for k in ("contexts", "answer", "prob", "number", "comma"))
    comma = int(comma)
    step = c[:, 1]
    sure = prob >= .5
    masks = {"deciding": sure & (step != 1), "step 1, confident": sure & (step == 1), "all, step 1 excluded": step != 1,
             "top probability >= 0.7, step 1 excluded": (prob >= .7) & (step != 1),
             "top probability >= 0.9, step 1 excluded": (prob >= .9) & (step != 1)}
    masks = {k: m for k, m in masks.items() if m.any()}
    with ProcessPoolExecutor(4) as pool:
        got = dict(zip(masks, pool.map(verdict, [(c[m], answer[m], number, comma) for m in masks.values()])))
    report = {k: v[0] for k, v in got.items()}
    for r in report.values():
        assert not (r["nuncov"] or r["nmissing"] or r["ninvalid"])
    bad = np.zeros(len(c), bool)
    everywhere = np.flatnonzero(masks["all, step 1 excluded"])
    bad[everywhere] = got["all, step 1 excluded"][1]
    m = masks["deciding"]
    assert (bad[m] == got["deciding"][1]).all()

    def split(column):
        return {int(v): {"contexts": int(((column == v) & (step != 1)).sum()), "confident": int((m & (column == v)).sum()),
                         "mismatches": int((m & bad & (column == v)).sum())} for v in np.unique(column) if v != 1}

    by_step = split(step)
    value = {int(t): v for v, t in enumerate(number)}
    said = np.array([value.get(int(t), -1) for t in answer])
    final = c[:, 2] + (c[:, 0] - 1) * step
    half = np.random.default_rng(0).random(len(c)) < .5
    table = {}
    for i in np.flatnonzero(half):
        table.setdefault((int(final[i]), int(step[i])), []).append(int(answer[i]))
    test = m & ~half
    lookup = [max(sorted(set(t)), key=t.count) if (t := table.get((int(final[i]), int(step[i])))) else None
              for i in np.flatnonzero(test)]
    hit = [a is not None for a in lookup]
    wrong = [a is not None and a != t for a, t in zip(lookup, answer[test].tolist())]
    result = {"verdict": decide((report["deciding"]["ndomain"], report["deciding"]["nmiss"]),
                                {s: (r["confident"], r["mismatches"]) for s, r in by_step.items()}),
              "left_out_share": 1 - m.sum() / (step != 1).sum(), "counts": report, "by_step": by_step,
              "by_terms": split(c[:, 0]),
              "comparisons_mismatches_on_deciding": {
                  "last + 1": int((said != final + 1)[m].sum()), "repeat last": int((said != final)[m].sum()),
                  "lookup": {"scored": int(test.sum()), "answered": sum(hit), "mismatches": sum(wrong)}},
              "answers_not_a_number_on_deciding": int((said < 0)[m].sum()),
              "mismatch_examples": [{"terms": int(k), "step": int(s), "start": int(a), "said": int(v), "prob": round(float(p), 3)}
                                    for (k, s, a), v, p in zip(c[m & bad][:60], said[m & bad], prob[m & bad])]}
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "mismatch_examples"}))


if __name__ == "__main__":
    {"collect": collect, "judge": judge}[sys.argv[1]](*sys.argv[2:])
