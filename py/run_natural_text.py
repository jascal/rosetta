"""Select, freeze and judge n-gram rules on real text. Protocol: docs/natural-text-protocol.md.

usage: run_natural_text.py select DATA_DIR STUDY_DIR [WINDOWS ...]   (default 12352 37056 123520)
       run_natural_text.py judge  DATA_DIR STUDY_DIR [SPLIT]         (default test)
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from certificate import check

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = (3, 5, 10, 20, 30, 50, 100, 200, 500)
DETERMINISM = (.8, .85, .9, .93, .95, .97, .98, .99, 1.)
TARGETS = {"at_most_5_percent": .045, "at_most_1_percent": .009}      # validation limits, a tenth below the target
SOURCES = ("py/run_natural_text.py", "py/collect_natural_text.py", "py/certificate.py", "dl/natural_text_ngram.dl",
           "dl/equiv.dl", "dl/argmax_adapter.dl", "docs/natural-text-protocol.md", "models/pythia160m/circuits.dl")
COUNTS = {k: int for k in ("ndomain", "nmiss", "nuncov", "nmissing", "ninvalid")}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(data, split, limit=None):
    z = np.load(data / f"{split}_tokens.npz")
    answers = np.concatenate([np.load(p) for p in sorted(data.glob(f"{split}_[0-9]*.npy"))])[:limit]
    return z["x"][:len(answers)], answers, z["article"][:len(answers)]


def keys(x, k):
    """64-bit rolling hash of the last k tokens; only positions >= k-1 are meaningful. Souffle rechecks exactly."""
    h = np.zeros(x.shape, np.uint64)
    for j in range(k):
        s = np.zeros_like(h)
        s[:, j:] = x[:, :x.shape[1] - j].astype(np.uint64) + np.uint64(1)
        h = (h ^ (h >> np.uint64(29))) * np.uint64(0x9E3779B97F4A7C15) + s
    return h


def table(x, a, k):
    """Suffixes of length k with support >= 3 and determinism >= 0.8: hash, answer, support, determinism, tokens."""
    n, length = x.shape
    h = keys(x, k)[:, k - 1:].ravel()
    ans = a[:, k - 1:].ravel()
    order = np.argsort(h, kind="stable")
    h, ans = h[order], ans[order]
    start = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
    support = np.diff(np.r_[start, len(h)])
    big = support >= SUPPORT[0]
    inside = np.repeat(big, support)
    h, ans, order = h[inside], ans[inside], order[inside]
    sub = np.lexsort((ans, h))
    h, ans, order = h[sub], ans[sub], order[sub]
    run = np.flatnonzero(np.r_[True, (h[1:] != h[:-1]) | (ans[1:] != ans[:-1])])
    count = np.diff(np.r_[run, len(h)])
    group = np.flatnonzero(np.r_[True, h[run][1:] != h[run][:-1]])
    total = np.add.reduceat(count, group)
    gid = np.repeat(np.arange(len(group)), np.diff(np.r_[group, len(run)]))
    best = np.lexsort((-count, gid))
    best = best[np.flatnonzero(np.r_[True, gid[best][1:] != gid[best][:-1]])]
    share = count[best] / total
    keep = share >= DETERMINISM[0]
    best = best[keep]
    row, col = np.divmod(order[run[best]], length - k + 1)
    tokens = np.stack([x[row, col + j] for j in range(k)], 1)
    return h[run[best]], ans[run[best]], total[keep], share[keep], tokens


def tables(args):
    data, windows = args
    x, a, _ = load(data, "train", windows)
    assert len(x) == windows, (len(x), windows)
    return [table(x, a, k) for k in range(1, 6)]


def predict(tabs, x, support, determinism):
    out, rules = np.full(x.shape, -1), 0
    for k, (h, a, sup, det, _) in enumerate(tabs, 1):
        ok = (sup >= support) & (det >= determinism)
        rules += int(ok.sum())
        if ok.any():
            u, answer, q = h[ok], a[ok], keys(x, k)
            at = np.minimum(np.searchsorted(u, q), len(u) - 1)
            hit = u[at] == q
            hit[:, :k - 1] = False
            out[hit] = answer[at][hit]
    return out, rules


def select(data, study, scales):
    study.mkdir(parents=True, exist_ok=True)
    if (study / "frozen.json").exists():
        raise SystemExit("already frozen")
    x, a, _ = load(data, "validation")
    chosen, grid = {}, {}
    with ProcessPoolExecutor(2) as pool:
        for windows, tabs in zip(scales, pool.map(tables, [(data, s) for s in scales])):
            rows = []
            for s, d in itertools.product(SUPPORT, DETERMINISM):
                p, rules = predict(tabs, x, s, d)
                fired = p >= 0
                rows.append((s, d, rules, int(fired.sum()), int((fired & (p != a)).sum())))
            grid[windows] = rows
            for name, limit in TARGETS.items():
                fit = [r for r in rows if r[3] and r[4] / r[3] <= limit]
                if not fit:
                    continue
                s, d, rules, fired, wrong = max(fit, key=lambda r: (r[3], -r[4]))
                key = f"{windows}_{name}"
                np.savez_compressed(study / f"rules_{key}.npz", **{
                    f"rule{k}": np.column_stack([t[4], t[1]])[(t[2] >= s) & (t[3] >= d)].astype(np.int32)
                    for k, t in enumerate(tabs, 1)})
                chosen[key] = {"windows": windows, "target": name, "support": s, "determinism": d, "rules": rules,
                               "validation_coverage": fired / x.size, "validation_disagreement": wrong / fired}
                print(key, chosen[key], flush=True)
    (study / "validation_grid.json").write_text(json.dumps(
        {"columns": ["support", "determinism", "rules", "fired", "wrong"], "contexts": x.size, "grid": grid}) + "\n")
    (study / "frozen.json").write_text(json.dumps({
        "chosen": chosen, "sources": {p: sha(ROOT / p) for p in SOURCES},
        "data": {p.name: sha(p) for p in sorted(data.glob("train_tokens.npz")) + sorted(data.glob("validation_*"))},
        "rules": {p.name: sha(p) for p in sorted(study.glob("rules_*.npz"))}}, indent=1) + "\n")


def facts(x, a, context):
    """Every position of every window is one instance, given by its last `context` tokens."""
    n, length = x.shape
    tok = []
    for w, row in enumerate(x.tolist()):
        for p in range(length):
            lo = max(0, p + 1 - context)
            tok.append("".join(f"{w * length + p}\t{q - lo}\t{row[q]}\n" for q in range(lo, p + 1)))
    return {"tok": "".join(tok), "ref": "".join(f"{i}\t{t}\n" for i, t in enumerate(a.ravel().tolist())),
            "domain": "".join(f"{i}\n" for i in range(x.size))}


def interval(fired, wrong, contexts, article, draws=10_000):
    """95% intervals for coverage and disagreement, resampling whole articles."""
    _, gid = np.unique(article, return_inverse=True)
    f, w, c = (np.bincount(gid, v) for v in (fired, wrong, contexts))
    pick = np.random.default_rng(0).integers(0, len(c), (draws, len(c)))
    fs, ws, cs = f[pick].sum(1), w[pick].sum(1), c[pick].sum(1)
    q = lambda v: np.quantile(v, [.025, .975]).tolist()
    return q(fs / cs), q(ws[fs > 0] / fs[fs > 0]) if (fs > 0).any() else None


def score(x, a, article, candidate, extra, context, block):
    """Run equiv.dl over all contexts in blocks; coverage and disagreement come from its verdict relations."""
    fired, wrong = np.zeros(len(x)), np.zeros(len(x))
    evidence = hashlib.sha256()
    for b in range(0, len(x), block):
        part = slice(b, b + block)
        n = x[part].size
        result = check(ROOT / "dl/equiv.dl", candidate, {**facts(x[part], a[part], context), **extra}, COUNTS)
        if "error" in result or result["ndomain"] != n or result["nmissing"] or result["ninvalid"]:
            raise SystemExit(f"verifier problem: {str(result)[:500]}")
        off = np.zeros(n, bool)
        off[[int(r[0]) for r in result["relations"]["uncovered"]]] = True
        bad = np.zeros(n, bool)
        bad[[int(r[0]) for r in result["relations"]["mismatch"]]] = True
        assert off.sum() == result["nuncov"]
        fired[part] = (~off).reshape(-1, x.shape[1]).sum(1)
        wrong[part] = bad.reshape(-1, x.shape[1]).sum(1)
        evidence.update(json.dumps(result["relations"], sort_keys=True).encode())
    cover, rate = interval(fired, wrong, np.full(len(x), x.shape[1]), article)
    return {"contexts": x.size, "fired": int(fired.sum()), "mismatches": int(wrong.sum()),
            "coverage": fired.sum() / x.size, "coverage_95": cover,
            "disagreement": wrong.sum() / fired.sum() if fired.any() else None, "disagreement_95": rate,
            "verdict_sha256": evidence.hexdigest()}


def judge(data, study, split):
    frozen = json.loads((study / "frozen.json").read_text())
    for name, want in frozen["sources"].items():
        assert sha(ROOT / name) == want, f"{name} changed after the freeze"
    for name, want in frozen["rules"].items():
        assert sha(study / name) == want, f"{name} changed after the freeze"
    x, a, article = load(data, split)
    report = {"split": split, "articles": len(np.unique(article)), "results": {}}
    old = study / "old_rules_with_adapter.dl"
    old.write_text((ROOT / "dl/argmax_adapter.dl").read_text() + (ROOT / "models/pythia160m/circuits.dl").read_text())
    with ProcessPoolExecutor(4) as pool:
        baseline = pool.submit(score, x, a, article, old, {"temp": "1.0\n"}, 32, 200)
        jobs = {}
        for key in frozen["chosen"]:
            z = np.load(study / f"rules_{key}.npz")
            extra = {k: "".join("\t".join(map(str, r)) + "\n" for r in z[k].tolist()) for k in z.files}
            jobs[key] = pool.submit(score, x, a, article, ROOT / "dl/natural_text_ngram.dl", extra, 5, 400)
        for key, job in jobs.items():
            report["results"][key] = {**frozen["chosen"][key], **job.result()}
            print(key, json.dumps(report["results"][key]), flush=True)
        report["old_300_window_rules"] = baseline.result()
    old.unlink()
    print("old", json.dumps(report["old_300_window_rules"]))
    if split == "test":
        main_result = report["results"][f"{max(i['windows'] for i in frozen['chosen'].values())}_at_most_5_percent"]
        cover = main_result["coverage"]
        report["decision"] = ("error target missed" if main_result["disagreement"] > .05 else
                              "extend to the other models" if cover >= .10 else
                              "recipe plateaus: stop adding n-gram rules" if cover < .05 else "decide on the slope")
        print("DECISION", report["decision"])
    (study / f"{split}_report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    phase, data_dir, study_dir, *rest = sys.argv[1:]
    if phase == "select":
        select(Path(data_dir), Path(study_dir), [int(r) for r in rest] or [12352, 37056, 123520])
    else:
        judge(Path(data_dir), Path(study_dir), rest[0] if rest else "test")
