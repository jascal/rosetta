"""Find a few simple sequence features that determine a host's answer, and certify the resulting table in Datalog.

usage: learn_feature_table.py HOST.npz OUT.json [windows]      ("windows": nearby tokens and position only, for comparison)

Rules are learned on a random tenth of the sequences (at least 100) and judged on every sequence, at positions where the host's
top probability is at least 0.5. Protocol: docs/planted-algorithms-prereg.md.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from certificate import check

ROOT = Path(__file__).resolve().parents[1]
MAX_ERROR, MAX_ROWS, MIN_SUPPORT = .001, 100, 3       # per kept row in training; also the pass limits
COMPLETE, PARTIAL = .995, .25                          # coverage needed for each verdict
KEYS = ("ndomain", "nmiss", "nuncov", "nmissing", "ninvalid")


def features(x, symbols):
    """name -> (values >= -1 for every sequence and position, Datalog definition of f(I, V))."""
    n, out = x.shape[1], {}
    q = "query(I,P)"
    for j in range(-3, 4):
        v = np.full(x.shape, -1)
        v[:, max(0, -j):n - max(0, j)] = x[:, max(0, j):n - max(0, -j)]
        out[f"token at {j:+d}" if j else "current token"] = v, f"f(I,V) :- {q}, tok(I,P+({j}),V).\nf(I,-1) :- {q}, R=P+({j}), !tok(I,R,_)."
    out["position"] = np.broadcast_to(np.arange(n), x.shape), f"f(I,P) :- {q}."
    for name, v, e in (("first token", x[:, :1], "0"), ("last token", x[:, -1:], str(n - 1)), ("mirrored token", x[:, ::-1], f"{n - 1}-P")):
        out[name] = np.broadcast_to(v, x.shape), f"f(I,V) :- {q}, tok(I,{e},V)."
    hot = x[:, :, None] == np.arange(symbols)
    upto = hot.cumsum(1)
    whole = np.broadcast_to(upto[:, -1:], upto.shape)
    for where, c, test in (("so far", upto, ", R<=P"), ("from here on", whole - upto + hot, ", R>=P"), ("in all", whole, "")):
        for s in range(symbols):
            out[f"count of {s} {where}"] = c[..., s], f"f(I,N) :- {q}, N = count : {{ tok(I,R,{s}){test} }}."
    own = lambda c: np.take_along_axis(c, x[:, :, None].astype(int), 2)[..., 0]
    for where, c, test in (("before", upto - hot, ", R<P"), ("after", whole - upto, ", R>P"), ("in all", whole, "")):
        out[f"count of current token {where}"] = own(c), f"f(I,N) :- {q}, tok(I,P,T), N = count : {{ tok(I,R,T){test} }}."
    out["different tokens so far"] = (upto > 0).sum(2), f"g(I,T) :- {q}, tok(I,R,T), R<=P.\nf(I,N) :- {q}, N = count : {{ g(I,_) }}."
    out["different tokens in all"] = (whole > 0).sum(2), f"g(I,T) :- tok(I,_,T).\nf(I,N) :- {q}, N = count : {{ g(I,_) }}."
    return out


def fit(columns, answer, outputs):
    """Table over the joint value of the columns. Keeps a row if training saw it often enough and it is almost always right."""
    key, sizes = np.zeros(len(answer), np.int64), []
    for c in columns:
        sizes.append(int(c.max()) + 2)
        key = key * sizes[-1] + c + 1
    count = np.bincount(key * outputs + answer, minlength=int(np.prod(sizes)) * outputs).reshape(-1, outputs)
    seen, best = count.sum(1), count.max(1)
    keep = (seen >= MIN_SUPPORT) & (seen - best <= MAX_ERROR * seen)
    return int(keep.sum()), int(seen[keep].sum()), keep, count, sizes


def search(feats, train, answer, names):
    """Of the feature sets with at most MAX_ROWS rows and coverage within 0.1% of the best, the one with fewest rows."""
    outputs = int(answer.max()) + 1
    cols = {k: feats[k][0][train[0]][train[1]] for k in names}
    found = []
    for size in (1, 2, 3):
        for combo in combinations(names, size):
            rows, covered, *_ = fit([cols[k] for k in combo], answer, outputs)
            if 0 < rows <= MAX_ROWS:
                found.append((rows, -covered, size, combo))
    if not found:
        return names[:1], {}
    most = -min(f[1] for f in found)
    combo = min(f for f in found if -f[1] >= most - .001 * len(answer))[-1]
    _, _, keep, count, sizes = fit([cols[k] for k in combo], answer, outputs)
    table = {}
    for key in np.flatnonzero(keep):
        k, values = int(key), []
        for s in reversed(sizes):
            k, r = divmod(k, s)
            values.append(r - 1)
        table[tuple(reversed(values))] = int(count[key].argmax())
    return combo, table


def grade(coverage, error, rows):
    if rows > MAX_ROWS or error > MAX_ERROR or coverage < PARTIAL:
        return "no"
    return "complete" if coverage >= COMPLETE else "partial"


def circuit(feats, combo):
    text = [".decl query(i:number, p:number)", ".input query"]
    for i, name in enumerate(combo):
        d = feats[name][1].replace("f(I", f"f{i}(I").replace("g(I", f"g{i}(I")
        text += [f"// {name}", f".decl f{i}(i:number, v:number)"] + ([f".decl g{i}(i:number, t:number)"] if "g(I" in feats[name][1] else []) + [d]
    v = [f"V{i}" for i in range(len(combo))]
    text += [f".decl table({', '.join(f'v{i}:number' for i in range(len(combo)))}, out:number)", ".input table",
             ".decl cdecide(inst:number, out:number)",
             f"cdecide(I,T) :- {', '.join(f'f{i}(I,V{i})' for i in range(len(combo)))}, table({','.join(v)},T)."]
    return "\n".join(text) + "\n"


def verify(job):
    path, x, answer, sure, table = job
    n = x.shape[1]
    tok, query, ref, dom = [], [], [], []
    for s, row in enumerate(x.tolist()):
        for p in range(n):
            if sure[s, p]:
                i = s * n + p
                tok += [f"{i}\t{r}\t{t}\n" for r, t in enumerate(row)]
                query.append(f"{i}\t{p}\n")
                ref.append(f"{i}\t{answer[s, p]}\n")
                dom.append(f"{i}\n")
    if not dom:
        return dict.fromkeys(KEYS, 0)
    r = check(ROOT / "dl/equiv.dl", Path(path), {"tok": "".join(tok), "query": "".join(query), "ref": "".join(ref), "domain": "".join(dom),
              "table": "".join("\t".join(map(str, (*k, v))) + "\n" for k, v in table.items())}, {k: int for k in KEYS})
    if "error" in r:
        raise SystemExit(str(r)[:800])
    return {k: r[k] for k in KEYS}


def run(host, windows=False):
    z = np.load(host)
    x, answer, sure = z["x"].astype(np.int64), z["answer"].astype(np.int64), z["prob"] >= .5
    feats = features(x, int(z["symbols"]))
    names = [k for k in feats if not windows or k.startswith("token at") or k in ("current token", "position")]
    pick = np.sort(np.random.default_rng(0).permutation(len(x))[:max(100, len(x) // 10)])
    combo, table = search(feats, (pick, sure[pick]), answer[pick][sure[pick]], names)
    path = Path(host).with_suffix(".windows.dl" if windows else ".dl")
    path.write_text(circuit(feats, combo))
    cuts = np.array_split(np.arange(len(x)), 12)
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(verify, [(path, x[c], answer[c], sure[c], table) for c in cuts]))
    total = {k: sum(p[k] for p in parts) for k in KEYS}
    assert total["ndomain"] == sure.sum() and not total["nmissing"] and not total["ninvalid"]
    got = np.array([[table.get(t, -1) for t in zip(*r)] for r in zip(*(feats[k][0].tolist() for k in combo))])
    assert ((got != answer) & (got >= 0) & sure).sum() == total["nmiss"] and ((got < 0) & sure).sum() == total["nuncov"]
    unseen = np.ones(len(x), bool)
    unseen[pick] = False
    fresh = sure & unseen[:, None] & (got >= 0)
    decided = total["ndomain"] - total["nuncov"]
    coverage, error = decided / total["ndomain"], total["nmiss"] / max(1, decided)
    return {"features": combo, "rows": len(table), "counts": total, "coverage": coverage, "error": error,
            "error_on_unseen_sequences": float((got != answer)[fresh].mean()) if fresh.any() else None,
            "confident_share": float(sure.mean()), "all_inputs": bool(z["all_inputs"]), "sequences": len(x), "training_sequences": len(pick),
            "answers_used": len(np.unique(answer[sure])), "commonest_answer_share": float(np.bincount(answer[sure]).max() / sure.sum()),
            "verdict": grade(coverage, error, len(table)), "table": [[*map(int, k), v] for k, v in table.items()]}


if __name__ == "__main__":
    result = run(sys.argv[1], sys.argv[3:] == ["windows"])
    Path(sys.argv[2]).write_text(json.dumps(result) + "\n")
    print(Path(sys.argv[1]).stem, json.dumps({k: v for k, v in result.items() if k != "table"}))
