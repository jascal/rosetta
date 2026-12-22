"""Half-step test on confident mistakes. Protocol: docs/half-step-prereg.md.

usage: run_half_step.py collect OUT_DIR          (GPU; needs torch and transformers; one file per format, resumable)
       run_half_step.py judge   OUT_DIR
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = "EleutherAI/pythia-1.4b"
FORMATS = {"and": (" ", " and", 557), "line": ("", "\n", 530), "arrow": (" ", " ->", 557)}
STEPS = [s for m in (2, 4, 6, 8, 10, 12, 16, 20) for s in (m, -m)]
KEYS = ("ndomain", "nmiss", "nuncov", "nmissing", "ninvalid")
# Fixed alternatives, as the number added to the last term for signed step s (d = its direction).
OTHERS = {"add 1": lambda s, d: d, "add 2": lambda s, d: 2 * d, "add 10": lambda s, d: 10 * d, "repeat last": lambda s, d: 0 * s,
          "go back one term": lambda s, d: -s, "correct plus 1": lambda s, d: s + 1, "correct minus 1": lambda s, d: s - 1,
          "twice the step": lambda s, d: 2 * s}


def contexts(top):
    return np.array([(k, s, a) for k in (4, 6, 8) for s in STEPS for a in range(top + 1) if 0 <= a + k * s <= top])


def tokens(c, number, sep):
    """Token rows for contexts that share one length."""
    k = c[0, 0]
    x = np.zeros((len(c), k, 1 + len(sep)), np.int64)
    x[:, :, 0] = number[c[:, 2, None] + c[:, 1, None] * np.arange(k)]
    x[:, :, 1:] = sep
    return x.reshape(len(c), -1)


def collect(out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda().eval()
    for name, (lead, sep, top) in FORMATS.items():
        if (out / f"{name}.npz").exists():
            continue
        number = [tok(f"{lead}{v}")["input_ids"] for v in range(top + 1)]
        assert all(len(t) == 1 for t in number)
        number, joint = np.array(number)[:, 0], tok(sep)["input_ids"]
        c = contexts(top)
        answer, prob = np.zeros(len(c), np.int64), np.zeros(len(c), np.float32)
        for k in (4, 6, 8):
            rows = np.flatnonzero(c[:, 0] == k)
            x = tokens(c[rows], number, joint)
            for r, row in zip(x[::997], c[rows][::997]):
                text = "".join(f"{lead}{row[2] + i * row[1]}{sep}" for i in range(k))
                assert tok(text)["input_ids"] == r.tolist(), text
            with torch.no_grad():
                for i in range(0, len(rows), 128):
                    p, a = model(torch.from_numpy(x[i:i + 128]).cuda(), logits_to_keep=1).logits[:, -1].softmax(-1).max(-1)
                    answer[rows[i:i + 128]], prob[rows[i:i + 128]] = a.cpu().numpy(), p.cpu().numpy()
        np.savez_compressed(out / f"{name}.npz", contexts=c, answer=answer, prob=prob, number=number, sep=np.array(joint))
        print(name, len(c), flush=True)


def verdict(c, answer, number, sep):
    """equiv.dl on these contexts: its counts, and which ones the rule does not predict."""
    from certificate import check
    tok = []
    for k in np.unique(c[:, 0]):
        rows = np.flatnonzero(c[:, 0] == k)
        for i, r in zip(rows.tolist(), tokens(c[rows], number, sep).tolist()):
            tok += [f"{i}\t{j}\t{t}\n" for j, t in enumerate(r)]
    r = check(ROOT / "dl/equiv.dl", ROOT / "dl/half_step.dl",
              {"tok": "".join(tok), "ref": "".join(f"{i}\t{t}\n" for i, t in enumerate(answer.tolist())),
               "domain": "".join(f"{i}\n" for i in range(len(c))), "gap": f"{1 + len(sep)}\n",
               "number": "".join(f"{t}\t{v}\n" for v, t in enumerate(number.tolist()))}, {k: int for k in KEYS})
    if "error" in r or r["nuncov"] or r["nmissing"] or r["ninvalid"]:
        raise SystemExit(str(r)[:500])
    bad = np.zeros(len(c), bool)
    bad[[int(x[0]) for x in r["relations"]["mismatch"]]] = True
    return {k: r[k] for k in KEYS} | {"certified": r["certified"]}, bad


def decide(hits, best_other):
    """The registered rule. hits: {format: (mistakes, predicted)} at steps of 6 or more."""
    n, h = (sum(v[i] for v in hits.values()) for i in (0, 1))
    if n < 300 or min(v[0] for v in hits.values()) < 50:
        return "not testable"
    if h / n < .25 or h <= best_other:
        return "fail"
    return "pass" if h / n >= .5 and h >= 2 * best_other and all(b / a >= .3 for a, b in hits.values()) else "mixed"


def judge(out):
    out = Path(out)
    report, step, terms, added, hit, form = {"formats": {}}, [], [], [], [], []
    for name in FORMATS:
        z = np.load(out / f"{name}.npz")
        c, answer, prob, number, sep = (z[k] for k in ("contexts", "answer", "prob", "number", "sep"))
        value = {int(t): v for v, t in enumerate(number)}
        said = np.array([value.get(int(t), -1) for t in answer])
        s, last = c[:, 1], c[:, 2] + (c[:, 0] - 1) * c[:, 1]
        sure = prob >= .5
        wrong = sure & (said >= 0) & (said != last + s)
        counts, bad = verdict(c[wrong], answer[wrong], number, sep)
        assert (bad == (said != last + s // 2)[wrong]).all()
        report["formats"][name] = {"contexts": len(c), "confident": int(sure.sum()), "not_a_number": int((sure & (said < 0)).sum()),
                                   "equiv_on_all_mistakes": counts,
                                   "confident_by_step": {int(v): {"correct": int((sure & (s == v) & (said == last + s)).sum()),
                                                                  "mistakes": int((wrong & (s == v)).sum())} for v in STEPS}}
        step.append(s[wrong]); terms.append(c[wrong, 0]); added.append((said - last)[wrong]); hit.append(~bad)
        form += [name] * int(wrong.sum())
    step, terms, added, hit, form = *map(np.concatenate, (step, terms, added, hit)), np.array(form)
    big = np.abs(step) >= 6
    others = {k: int((added == f(step, np.sign(step)))[big].sum()) for k, f in OTHERS.items()}
    hits = {f: (int((big & (form == f)).sum()), int((big & hit & (form == f)).sum())) for f in FORMATS}

    def split(column, mask):
        return {str(v): [int((mask & (column == v)).sum()), int((mask & hit & (column == v)).sum())] for v in np.unique(column[mask])}

    n, h = int(big.sum()), int((big & hit).sum())
    result = {"verdict": decide(hits, max(others.values())), "deciding_mistakes": n, "predicted": h, "share": h / n,
              "by_format": hits, "comparisons_predicted": others, "by_step": split(step, big), "by_terms": split(terms, big),
              "steps_2_and_4": split(step, ~big),
              "added_by_size_of_step": {str(v): Counter((added * np.sign(step))[np.abs(step) == v].tolist()).most_common(8)
                                        for v in np.unique(np.abs(step))}} | report
    (out / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    {"collect": collect, "judge": judge}[sys.argv[1]](sys.argv[2])
