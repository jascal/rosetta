"""Learn a short Datalog program for a sequence host: a feature table, or a pointer rule. Protocol: docs/relational-rules-prereg.md.

usage: learn_sequence_program.py HOST.npz OUT.json [tables]      ("tables": the previous study's kind of rule only)

Table:   up to three features determine the answer directly.
Pointer: up to two features say which value to read (a token, a maximum, a sum, ...) or a fixed answer; one decoder maps value to answer.
Learned on 3,000 sequences, judged on the rest, at positions where the host's top probability is at least 0.5.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from certificate import check

ROOT = Path(__file__).resolve().parents[1]
MAX_ERROR, MAX_ROWS, MIN_SUPPORT, TRAIN = .001, 100, 3, 3000
COMPLETE, PARTIAL = .995, .25
CELLS, VALUES = 30_000, 128                 # largest table index space tried; largest range of values a pointer may read
KEYS = ("ndomain", "nmiss", "nuncov", "nmissing", "ninvalid")


def features(x, symbols, ordered):
    """name -> (integer values for every sequence and position, Datalog definition of f(I,V)). Tokens are ranks 0..symbols-1."""
    n, out, q = x.shape[1], {}, "query(I,P)"
    here = np.broadcast_to(np.arange(n), x.shape)
    out["position"] = here, f"f(I,P) :- {q}."
    out["current token"] = x, f"f(I,V) :- {q}, tok(I,P,V)."
    for j in (-1, 1, -2, 2, -3, 3):
        v = np.full(x.shape, -1)
        v[:, max(0, -j):n - max(0, j)] = x[:, max(0, j):n - max(0, -j)]
        out[f"token at {j:+d}"] = v, f"f(I,V) :- {q}, tok(I,P+({j}),V).\nf(I,-1) :- {q}, R=P+({j}), !tok(I,R,_)."
    ends = {"first token": (x[:, :1], "0"), "last token": (x[:, -1:], str(n - 1)), "mirrored token": (x[:, ::-1], f"{n - 1}-P")}
    for name, (v, e) in ends.items():
        out[name] = np.broadcast_to(v, x.shape), f"f(I,V) :- {q}, tok(I,{e},V)."
    same = x[:, :, None] == x[:, None, :]
    back = np.tri(n, dtype=bool)
    scope = {"before": (back & ~np.eye(n, dtype=bool), ", R<P"), "after": (~back, ", R>P"), "in all": (np.ones((n, n), bool), "")}
    for where, (m, test) in scope.items():
        out[f"count of current token {where}"] = (same & m).sum(2), f"f(I,N) :- {q}, tok(I,P,T), N = count : {{ tok(I,R,T){test} }}."
    new = ~(same & (back & ~np.eye(n, dtype=bool))).any(2)
    out["different tokens so far"] = new.cumsum(1), f"g(I,P,T) :- {q}, tok(I,R,T), R<=P.\nf(I,N) :- {q}, N = count : {{ g(I,P,_) }}."
    out["different tokens in all"] = np.broadcast_to(new.sum(1, keepdims=True), x.shape), f"g(I,P,T) :- {q}, tok(I,_,T).\nf(I,N) :- {q}, N = count : {{ g(I,P,_) }}."
    out["positions equal to their mirror"] = (np.broadcast_to((x == x[:, ::-1]).sum(1, keepdims=True), x.shape),
                                              f"f(I,N) :- {q}, N = count : {{ tok(I,R,T), tok(I,{n - 1}-R,T) }}.")
    hot = x[:, :, None] == np.arange(symbols)
    for s in range(symbols):
        out[f"count of {s} so far"] = hot[..., s].cumsum(1), f"f(I,N) :- {q}, N = count : {{ tok(I,R,{s}), R<=P }}."
        out[f"count of {s} in all"] = (np.broadcast_to(hot[..., s].sum(1, keepdims=True), x.shape), f"f(I,N) :- {q}, N = count : {{ tok(I,R,{s}) }}.")
    if not ordered:
        for name in ("token at -1", "token at +1", "first token", "last token", "mirrored token"):
            out[f"current token same as {name}"] = (x == out[name][0]).astype(int), None
        return out
    far = np.full(x.shape, -1)
    for where, m in (("so far", back), ("from here on", back.T), ("in all", np.ones((n, n), bool))):
        test = {"so far": ", R<=P", "from here on": ", R>=P", "in all": ""}[where]
        grid = np.broadcast_to(x[:, None, :], same.shape)
        out[f"largest {where}"] = np.where(m, grid, -1).max(2), f"f(I,V) :- {q}, V = max T : {{ tok(I,R,T){test} }}."
        out[f"smallest {where}"] = np.where(m, grid, symbols).min(2), f"f(I,V) :- {q}, V = min T : {{ tok(I,R,T){test} }}."
        if where != "from here on":
            out[f"sum {where}"] = np.where(m, grid, 0).sum(2), f"f(I,V) :- {q}, V = sum T : {{ tok(I,R,T){test} }}."
    order = np.sort(x, 1)
    rank = "tok(I,_,V), L = count : { tok(I,R,T), T<V }, E = count : { tok(I,R,T), T<=V }"
    out["token when sorted up"] = order, f"f(I,V) :- {q}, {rank}, L<=P, P<E."
    out["token when sorted down"] = order[:, ::-1], f"f(I,V) :- {q}, {rank}, L<={n - 1}-P, {n - 1}-P<E."
    less = x[:, None, :] < x[:, :, None]
    for where in ("before", "in all"):
        m, test = scope[where]
        out[f"smaller tokens {where}"] = (less & m).sum(2), f"f(I,N) :- {q}, tok(I,P,C), N = count : {{ tok(I,R,T), T<C{test} }}."
        out[f"larger tokens {where}"] = (np.swapaxes(less, 1, 2) & m).sum(2), f"f(I,N) :- {q}, tok(I,P,C), N = count : {{ tok(I,R,T), T>C{test} }}."
    out["rises in all"] = (np.broadcast_to((x[:, 1:] > x[:, :-1]).sum(1, keepdims=True), x.shape),
                           f"f(I,N) :- {q}, N = count : {{ tok(I,R,A), tok(I,R+1,B), B>A }}.")
    out["falls in all"] = (np.broadcast_to((x[:, 1:] < x[:, :-1]).sum(1, keepdims=True), x.shape),
                           f"f(I,N) :- {q}, N = count : {{ tok(I,R,A), tok(I,R+1,B), B<A }}.")
    for name in ("token at -1", "token at +1", "first token", "last token", "mirrored token"):
        other = out[name][0]
        out[f"current token against {name}"] = np.where(other < 0, far, 1 + np.sign(x - other)), None
        out[f"current token plus {name}"] = np.where(other < 0, far, x + other), None
        out[f"current token minus {name}"] = np.where(other < 0, far, x - other + symbols), None
    for name in ("largest so far", "smallest so far", "largest in all", "smallest in all"):
        out[f"current token is {name}"] = (x == out[name][0]).astype(int), None
    out["current token plus position"] = x + here, f"f(I,V+P) :- {q}, tok(I,P,V)."
    out["current token minus position"] = x - here + n, f"f(I,V-P+{n}) :- {q}, tok(I,P,V)."
    return out


def definition(feats, name, tag, symbols):
    """Datalog for relation f<tag>(I,V), including the features built from another feature."""
    text = feats[name][1]
    if text is None:
        for word, rules in (
                (" same as ", ("f(I,1) :- query(I,P), tok(I,P,C), h(I,C).", "f(I,0) :- query(I,P), tok(I,P,C), !h(I,C).")),
                (" is ", ("f(I,1) :- query(I,P), tok(I,P,C), h(I,C).", "f(I,0) :- query(I,P), tok(I,P,C), !h(I,C).")),
                (" against ", ("f(I,-1) :- h(I,-1).", "f(I,2) :- query(I,P), tok(I,P,C), h(I,V), V>=0, C>V.", "f(I,1) :- query(I,P), tok(I,P,C), h(I,C).",
                               "f(I,0) :- query(I,P), tok(I,P,C), h(I,V), V>=0, C<V.")),
                (" plus ", ("f(I,-1) :- h(I,-1).", "f(I,C+V) :- query(I,P), tok(I,P,C), h(I,V), V>=0.")),
                (" minus ", ("f(I,-1) :- h(I,-1).", f"f(I,C-V+{symbols}) :- query(I,P), tok(I,P,C), h(I,V), V>=0."))):
            if word in name:
                inner = feats[name.split(word, 1)[1]][1].replace("f(I", "h(I")
                text = ".decl h(i:number, v:number)\n" + inner + "\n" + "\n".join(rules)
                break
    head = f"// {name}\n.decl f(i:number, v:number)\n" + (".decl g(i:number, p:number, t:number)\n" if "g(I" in text else "")
    text = head + text
    for r in "fgh":
        text = text.replace(f"{r}(I", f"{r}{tag}(I").replace(f".decl {r}(", f".decl {r}{tag}(")
    return text


def joint(columns):
    key, base = np.zeros(len(columns[0]), np.int64), []
    for c in columns:
        base.append(int(c.max()) + 2)
        key = key * base[-1] + c + 1
    return key, base


def unjoin(key, base):
    out = []
    for b in reversed(base):
        key, r = divmod(int(key), b)
        out.append(r - 1)
    return tuple(reversed(out))


def tables(cols, names, answer, outputs):
    """Every one-, two- and three-feature table small enough to try: (rows, covered, features)."""
    perhaps = [k for k in names if not k.startswith("count of ") or "current" in k]
    combos = [(k,) for k in names] + list(combinations(perhaps, 2)) + list(combinations(perhaps, 3))
    top = {k: int(cols[k].max()) + 2 for k in names}
    for combo in combos:
        if np.prod([top[k] for k in combo]) > CELLS / max(1, outputs / 16):
            continue
        key, _ = joint([cols[k] for k in combo])
        count = np.bincount(key * outputs + answer, minlength=outputs)
        count = np.pad(count, (0, -len(count) % outputs)).reshape(-1, outputs)
        seen, best = count.sum(1), count.max(1)
        keep = (seen >= MIN_SUPPORT) & (seen - best <= MAX_ERROR * seen)
        if 0 < keep.sum() <= MAX_ROWS:
            yield int(keep.sum()), int(seen[keep].sum()), combo


def make_table(cols, combo, answer, outputs):
    key, base = joint([cols[k] for k in combo])
    count = np.bincount(key * outputs + answer, minlength=outputs)
    count = np.pad(count, (0, -len(count) % outputs)).reshape(-1, outputs)
    seen, best = count.sum(1), count.max(1)
    keep = (seen >= MIN_SUPPORT) & (seen - best <= MAX_ERROR * seen)
    return {"kind": "table", "features": combo, "table": {unjoin(k, base): int(count[k].argmax()) for k in np.flatnonzero(keep)}}


def pointers(cols, names, answer, outputs):
    """Pointer rules over every choice of up to two selecting features: (rows, covered, program)."""
    small = [k for k in names if cols[k].max() <= 10 and not (k.startswith("count of ") and "current" not in k)]
    sources = [k for k in names if 2 <= len(np.unique(cols[k])) and cols[k].max() + 2 <= VALUES and not (k.startswith("count of ") and "current" not in k)]
    for keys in [()] + [(k,) for k in small] + list(combinations(small, 2)):
        cell, base = joint([cols[k] for k in keys]) if keys else (np.zeros(len(answer), np.int64), [])
        used, cell = np.unique(cell, return_inverse=True)
        if len(used) > 40:
            continue
        size = np.bincount(cell)
        fixed = np.bincount(cell * outputs + answer, minlength=len(used) * outputs).reshape(-1, outputs)
        steady = size - fixed.max(1) <= MAX_ERROR * size
        if steady.all() and not keys:
            continue
        counts, anchors = {}, []
        for s in sources:
            v = cols[s] + 1
            c = np.bincount((cell * VALUES + v) * outputs + answer, minlength=len(used) * VALUES * outputs).reshape(len(used), VALUES, outputs)
            counts[s] = c
            clean = size - c.max(2).sum(1) <= MAX_ERROR * size
            for i in np.flatnonzero(clean & ~steady):
                anchors.append((int(size[i]), int((c[i].sum(1) > 0).sum()), s, i))
        tried = set()
        for _, _, s, i in sorted(anchors, key=lambda a: (-a[0], a[1])):
            if s in tried or len(tried) >= 4:
                continue
            tried.add(s)
            decode = np.where(counts[s][i].sum(1) >= MIN_SUPPORT, counts[s][i].argmax(1), -1)
            choice, covered, read = {}, 0, set()
            for j in range(len(used)):
                if size[j] < MIN_SUPPORT:
                    continue
                if steady[j]:
                    choice[j] = int(fixed[j].argmax())
                    covered += int(size[j])
                    continue
                best = None
                for t in sources:
                    c = counts[t][j]
                    known = decode >= 0
                    ask = int(c[known].sum())
                    right = int(c[known, decode[known]].sum())
                    if ask >= MIN_SUPPORT and ask - right <= MAX_ERROR * ask and (best is None or ask > best[0]):
                        best = ask, t
                if best:
                    choice[j] = best[1]
                    covered += best[0]
                    read |= set(np.flatnonzero((counts[best[1]][j].sum(1) > 0) & (decode >= 0)).tolist())
            rows = len(choice) + len(read)
            if read and rows <= MAX_ROWS:
                yield rows, covered, {"kind": "pointer", "features": keys, "decode": {int(v) - 1: int(decode[v]) for v in sorted(read)},
                                      "choose": {unjoin(used[j], base) if keys else (): c for j, c in choice.items()}}


def learn(feats, pick, sure, answer, pointer=True):
    names = list(feats)
    cols = {k: feats[k][0][pick][sure].astype(np.int64) for k in names}
    outputs = int(answer.max()) + 1
    found = [(r, c, {"kind": "table", "features": f}) for r, c, f in tables(cols, names, answer, outputs)]
    if pointer:
        found += list(pointers(cols, names, answer, outputs))
    if not found:
        return {"kind": "table", "features": names[:1], "table": {}}
    most = max(c for _, c, _ in found)
    _, _, _, best = min((r, len(p["features"]), i, p) for i, (r, c, p) in enumerate(found) if c >= most - .001 * len(answer))
    return make_table(cols, best["features"], answer, outputs) if best["kind"] == "table" else best


def rows(p):
    return len(p["table"]) if p["kind"] == "table" else len(p["choose"]) + len(p["decode"])


def predict(p, feats, shape):
    keys = zip(*(feats[k][0].ravel().tolist() for k in p["features"])) if p["features"] else (() for _ in range(int(np.prod(shape))))
    if p["kind"] == "table":
        return np.array([p["table"].get(k, -1) for k in keys]).reshape(shape)
    read = {s: feats[s][0].ravel().tolist() for s in set(p["choose"].values()) if isinstance(s, str)}
    out = []
    for i, k in enumerate(keys):
        c = p["choose"].get(k, -1)
        out.append(p["decode"].get(read[c][i], -1) if isinstance(c, str) else c)
    return np.array(out).reshape(shape)


def circuit(p, feats, symbols):
    text = [".decl query(i:number, p:number)", ".input query", ".decl cdecide(inst:number, out:number)"]
    text += [definition(feats, k, i, symbols) for i, k in enumerate(p["features"])]
    m = len(p["features"])
    body = "".join(f"f{i}(I,V{i}), " for i in range(m))
    args, decl = "".join(f"V{i}," for i in range(m)), "".join(f"v{i}:number, " for i in range(m))
    if p["kind"] == "table":
        text += [f".decl table({decl}out:number)", *(f"table({','.join(map(str, (*k, v)))})." for k, v in p["table"].items()), f"cdecide(I,T) :- {body}table({args}T)."]
        return "\n".join(text) + "\n"
    names = sorted({c for c in p["choose"].values() if isinstance(c, str)})
    text += [definition(feats, k, m + i, symbols) for i, k in enumerate(names)]
    text += [f".decl read({decl}source:number)", f".decl fixed({decl}out:number)", ".decl decode(value:number, out:number)"]
    text += [f"read({','.join(map(str, (*k, names.index(c))))})." if isinstance(c, str) else f"fixed({','.join(map(str, (*k, c)))})." for k, c in p["choose"].items()]
    text += [f"decode({v},{t})." for v, t in p["decode"].items()]
    text += [f"cdecide(I,T) :- query(I,_), {body}read({args}{i}), f{m + i}(I,W), decode(W,T)." for i in range(len(names))]
    text += [f"cdecide(I,T) :- query(I,_), {body}fixed({args}T)."]
    return "\n".join(text) + "\n"


def verify(job):
    path, x, answer, sure = job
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
    r = check(ROOT / "dl/equiv.dl", Path(path), {"tok": "".join(tok), "query": "".join(query), "ref": "".join(ref), "domain": "".join(dom)}, {k: int for k in KEYS})
    if "error" in r:
        raise SystemExit(str(r)[:1500])
    return {k: r[k] for k in KEYS}


def grade(coverage, error, n_rows):
    if n_rows > MAX_ROWS or error > MAX_ERROR or coverage < PARTIAL:
        return "no"
    return "complete" if coverage >= COMPLETE else "partial"


def run(host, pointer=True, datalog=True):
    z = np.load(host)
    x, answer, sure = z["x"].astype(np.int64), z["answer"].astype(np.int64), z["prob"] >= .5
    symbols = int(z["symbols"])
    result = {"confident_share": float(sure.mean())}
    if sure.any():
        result["commonest_answer_share"] = float(np.bincount(answer[sure]).max() / sure.sum())
    if sure.mean() < .5 or result["commonest_answer_share"] >= .95:
        return result | {"verdict": "set aside"}
    feats = features(x, symbols, bool(z["ordered"]))
    fit = slice(0, TRAIN)
    p = learn(feats, fit, sure[fit], answer[fit][sure[fit]], pointer)
    got = predict(p, feats, x.shape)
    late = slice(TRAIN, None)
    one = make_table({"current token": x[fit][sure[fit]]}, ("current token",), answer[fit][sure[fit]], int(answer.max()) + 1)
    alone = predict(one, feats, x.shape)[late]
    asked = sure[late] & (alone >= 0)
    result["hard"] = grade(asked.sum() / sure[late].sum(), (alone != answer[late])[asked].mean() if asked.any() else 1, 1) != "complete"
    s, right, some = sure[late], got[late] == answer[late], got[late] >= 0
    counts = {"ndomain": int(s.sum()), "nmiss": int((s & some & ~right).sum()), "nuncov": int((s & ~some).sum())}
    if datalog:
        path = Path(host).with_suffix(".dl" if pointer else ".tables.dl")
        path.write_text(circuit(p, feats, symbols))
        cuts = np.array_split(np.arange(TRAIN, len(x)), 16)
        with ProcessPoolExecutor(4) as pool:
            parts = list(pool.map(verify, [(path, x[c], answer[c], sure[c]) for c in cuts]))
        total = {k: sum(q[k] for q in parts) for k in KEYS}
        assert all(total[k] == v for k, v in counts.items()) and not total["nmissing"] and not total["ninvalid"], (total, counts)
    decided = counts["ndomain"] - counts["nuncov"]
    coverage, error = decided / counts["ndomain"], counts["nmiss"] / max(1, decided)
    shown = {k: ([[*map(int, a), b] for a, b in v.items()] if k in ("table", "choose") else v) for k, v in p.items()}
    return result | {"verdict": grade(coverage, error, rows(p)), "rows": rows(p), "coverage": coverage, "error": error, "counts": counts,
                     "answers_used": len(np.unique(answer[sure])), "sequences_judged": len(x) - TRAIN, "program": shown}


if __name__ == "__main__":
    r = run(sys.argv[1], sys.argv[3:] != ["tables"])
    Path(sys.argv[2]).write_text(json.dumps(r) + "\n")
    p = r.get("program", {})
    print(Path(sys.argv[1]).stem, r["verdict"], "hard" if r.get("hard") else "", p.get("kind"), p.get("features"), sorted({str(c[-1]) for c in p.get("choose", []) if isinstance(c[-1], str)}),
          *(f"{k}={r[k]:.5g}" for k in ("rows", "coverage", "error", "confident_share", "commonest_answer_share") if k in r), r.get("counts"))
