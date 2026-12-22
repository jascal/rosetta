"""Small expressions over a sequence, searched bottom-up. One meaning in tensors (evaluate), one in Datalog (rules).

An expression gives an integer at every place:
  ("own",) ("place",) ("const", c)
  ("step", kind, step)                    any step of compose_program, rich_steps or derived_steps
  ("bin", how, a, b)                      two quantities combined
  ("if", test, a, b)                      a where the test is not 0, else b
  ("map", table, a)                       a value replaced through a table of (from, to) pairs
  ("pick", places, a)                     the parts a[i] at the places with places[p] = i
  ("moved", places)                       the sorted values in a fixed rearrangement
  ("then", e, f)                          f read on the digits that e gives
  ("outer", e)                            inside such an f: e read on the sequence before that step
  ("fold", way, start, test, then, else[, input])  a running value B carried along the sequence, updated from the own (or input) value C and its neighbour L
  ("agg", kind, window, q, rel, k, v, d)  over the places R of a window where k(R) rel q(here): a summary of v(R), or d if there are none
As a step, an expression answers with its value modulo 10.
"""
import re

import torch

import compose_program as old
import derived_steps as deep
import recover_unlisted as wide
import rich_steps as rich

N, V, D, P = old.N, old.V, old.D, rich.P
OWN, PLACE = ("own",), ("place",)
const = lambda c: ("const", c)
BIN = {"+": "V=A+B", "-": "V=A-B", "*": "V=A*B", "max": "V=max(A,B)", "min": "V=min(A,B)", "gap": "V=max(A-B,B-A)", "mean": "V=(A+B)/2", "%": "V=A%B", "/": "V=A/B",
       "=": ("A=B", "A!=B"), "<": ("A<B", "A>=B"), "<=": ("A<=B", "A>B")}
LEVEL = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "max": torch.maximum, "min": torch.minimum, "gap": lambda a, b: (a - b).abs(),
         "mean": lambda a, b: torch.div(a + b, 2, rounding_mode="trunc"), "=": lambda a, b: (a == b).int(), "<": lambda a, b: (a < b).int(), "<=": lambda a, b: (a <= b).int(),
         "%": lambda a, b: torch.fmod(a, b.clamp_min(1)), "/": lambda a, b: torch.div(a, b.clamp_min(1), rounding_mode="trunc")}
FREE = ["+", "-", "*", "max", "min", "gap", "mean", "=", "<", "<="]          # % and / are used with positive constants only
RELS = {"=": torch.eq, "!=": torch.ne, "<": torch.lt, ">": torch.gt, "any": lambda k, q: torch.ones_like(k == q)}
RELS |= {f"within {d}": (lambda k, q, d=d: (k - q).abs() <= d) for d in (1, 2, 3)}
RELS |= {f"next {w} around": (lambda k, q, w=w: (k - q) % N <= w) for w in (1, 2, 3)}
RELS |= {f"previous {w} around": (lambda k, q, w=w: (q - k) % N <= w) for w in (1, 2, 3)}
KINDS = ("first", "last", "max", "min", "sum", "count", "distinct", "average", "nearest")                                                      # and "product", used by list_edits.py


def aggregate(kind, m, v, d):
    """m [..., place, other], v [..., other] and d [..., place]: broadcast together."""
    t = v[..., None, :]
    some = m.any(-1)
    if kind in ("first", "last"):
        at = m.to(torch.int8).argmax(-1) if kind == "first" else N - 1 - m.flip(-1).to(torch.int8).argmax(-1)
        shape = torch.broadcast_shapes(at.shape, v.shape)
        got = v.expand(shape).gather(-1, at.expand(shape))
    elif kind == "max":
        got = torch.where(m, t, -10 ** 6).amax(-1)
    elif kind == "min":
        got = torch.where(m, t, 10 ** 6).amin(-1)
    elif kind == "sum":
        return torch.where(m, t, 0).sum(-1, dtype=torch.int32)
    elif kind == "product":
        got = torch.where(m, t, 1).int().cumprod(-1, dtype=torch.int32)[..., -1]
    elif kind == "count":
        return m.sum(-1, dtype=torch.int32)
    elif kind == "nearest":                                                 # the distance to the closest selected place, whatever v is
        got = torch.where(m, rich.OFF.abs().int(), 10 ** 6).amin(-1)
    elif kind == "average":
        got = torch.div(torch.where(m, t, 0).sum(-1, dtype=torch.int32), m.sum(-1, dtype=torch.int32).clamp_min(1), rounding_mode="trunc")
    else:
        return sum((m & (t == c)).any(-1).int() for c in range(V))
    return torch.where(some, got, d)


TESTS = {t: f for t, f in rich.CONDITIONS.items()} | {f"max(B-C,C-B)>={d}": (lambda c, l, b, d=d: (b - c).abs() >= d) for d in range(2, V)}
TESTS |= {"B=0": lambda c, l, b: b == 0, "B>=C": lambda c, l, b: b >= c} | {f"B+C>={t}": (lambda c, l, b, t=t: b + c >= t) for t in (8, 9, 10, 11, 12, 15, 16, 20)}
MOVES = {"B": lambda c, b: b, "max(0,B+C)": lambda c, b: (b + c).clamp_min(0), "C": lambda c, b: c, "B+1": lambda c, b: b + 1, "max(0,B-1)": lambda c, b: (b - 1).clamp_min(0), "B-1": lambda c, b: b - 1, "B+C": lambda c, b: b + c,
         "B-C": lambda c, b: b - c, "(B+C)/2": lambda c, b: torch.div(b + c, 2, rounding_mode="trunc"), "1-B": lambda c, b: 1 - b, "0": lambda c, b: b * 0, "1": lambda c, b: b * 0 + 1}
CARRY = {f"C*{m}+B/10": (lambda c, b, m=m: c * m + torch.div(b, 10, rounding_mode="trunc")) for m in range(2, V)}
CARRY |= {f"(B%{d})*10+C": (lambda c, b, d=d: torch.fmod(b, d) * 10 + c) for d in range(2, V)}
CARRY |= {f"(B*{k}+C)%{m}": (lambda c, b, k=k, m=m: torch.fmod(b * k + c, m)) for k in (1, 2, 3, 10) for m in range(2, 12)}
BEGIN = {"C": lambda c: c, "max(0,C)": lambda c: c.clamp_min(0), "0": lambda c: c * 0, "1": lambda c: c * 0 + 1} | {f"C*{m}": (lambda c, m=m: c * m) for m in range(2, V)}
BEGIN |= {f"C%{m}": (lambda c, m=m: torch.fmod(c, m)) for m in range(2, 12)}
BEGIN |= {f"C>={c}": None for c in range(1, V)}                             # 1 if so, else 0


def begin(start, c):
    return (c >= int(start[3:])).int() if start.startswith("C>=") else BEGIN[start](c)


def fold(specs, s):
    """specs share way and start: [len(specs), n, place] int32."""
    way, start = specs[0][:2]
    t = (s if way == "right" else s.flip(1)).int()
    tests, moves = list(dict.fromkeys(z[2] for z in specs)), list(dict.fromkeys(m for z in specs for m in z[3:5]))
    it, ia, ib = (torch.tensor(z, device=D) for z in ([tests.index(z[2]) for z in specs], [moves.index(z[3]) for z in specs], [moves.index(z[4]) for z in specs]))
    row, every = torch.arange(len(specs), device=D), MOVES | CARRY
    b = begin(start, t[:, 0])[None].expand(len(specs), -1)
    track = [b]
    for p in range(1, N):
        c, l = t[:, p][None], t[:, p - 1][None]
        ok = torch.stack([TESTS[k](c, l, b).expand_as(b) for k in tests])[it, row]
        new = torch.stack([every[k](c, b).expand_as(b) for k in moves]).int()
        b = torch.where(ok, new[ia, row], new[ib, row])
        track.append(b)
    out = torch.stack(track, 2)
    return out if way == "right" else out.flip(2)


def evaluate(e, s, memo=None):
    """[n, place] int32."""
    memo = {} if memo is None else memo
    if e not in memo:
        go = lambda x: evaluate(x, s, memo)
        kind = e[0]
        if kind == "map":
            t = torch.zeros(V, dtype=torch.int32, device=D)
            for a, b in e[1]:
                t[a] = b
            r = t[(go(e[2]) % V).long()]
        elif kind == "pick":
            r = torch.stack([go(q) for q in e[2]])[torch.tensor(e[1], device=D), :, P].T
        elif kind == "then":
            r = evaluate(e[2], digits(go(e[1])), {"outer": (s, memo)})
        elif kind == "outer":
            r = evaluate(e[1], *memo["outer"])
        elif kind == "own":
            r = s.int()
        elif kind == "place":
            r = P.int().expand_as(s)
        elif kind == "const":
            r = torch.full(s.shape, e[1], dtype=torch.int32, device=D)
        elif kind == "step":
            r = {"listed": lambda: old.steps(s.to(torch.int8)[None])[0, old.STEPS.index(e[2])], "rich": lambda: rich.apply(e[2], s.to(torch.int8)),
                 "derived": lambda: deep.apply(e[2], s.to(torch.int8)), "general": lambda: wide.run([("general", e[2])], s.to(torch.int8)), "quantity": lambda: deep.derived(s.to(torch.int16), [e[2]])[0]}[e[1]]().int()
        elif kind == "bin":
            r = LEVEL[e[1]](go(e[2]), go(e[3]))
        elif kind == "moved":
            r = go(SORTED[0])[:, list(e[1])]
        elif kind == "fold":
            r = fold([e[1:6]], go(e[6]) if len(e) > 6 else s)[0]
        elif kind == "if":
            r = torch.where(go(e[1]) != 0, go(e[2]), go(e[3]))
        else:
            _, how, w, q, rel, k, v, d = e
            m = RELS[rel](go(k)[:, None, :], go(q)[:, :, None]) & rich.WINDOW_MASK[rich.WHERE[w]]
            r = aggregate(how, m, go(v), go(d))
        memo[e] = r
    return memo[e]


def apply(e, s):
    return torch.cat([(evaluate(e, b) % V).to(torch.int8) for b in s.split(500)])


def rules(e, a, b):
    """Clauses for stream b from stream a: one relation per distinct part of the expression."""
    out, names = [], {}

    def node(x, bases=(a,)):
        a = bases[-1]                                                       # what is read; earlier entries are the sequences before
        if x == OWN:
            return a
        if x[0] == "outer":
            return visit(x[1], bases[:-1])
        if (x, bases) in names:
            return names[x, bases]
        kind = x[0]
        node = lambda y: visit(y, bases)
        if kind == "then":
            up = node(x[1])
            c = names[x, bases, "digits"] = f"d{len(names)}{b}"
            out.append(f"{c}(I,P,V) :- {up}(I,P,X), V=((X%10)+10)%10.")
            names[x, bases] = visit(x[2], (*bases, c))
            return names[x, bases]
        if kind == "moved":
            up = node(SORTED[0])
        if kind == "pick":
            pieces = [node(y) for y in x[2]]
        parts = [node(y) for y in x[2 if kind == "map" else 1:] if isinstance(y, tuple)] if kind in ("bin", "if", "agg", "fold", "map") else []
        n = names[x, bases] = f"e{len(names)}{b}"
        head, here = f"{n}(I,P,V) :- ", f"{a}(I,P,_)"
        if kind == "map":
            out.extend([f"t{n}({k},{v})." for k, v in x[1]] + [f"{head}{parts[0]}(I,P,W), t{n}(((W%10)+10)%10,V)."])
        elif kind == "pick":
            out.extend([f"q{n}({p},{i})." for p, i in enumerate(x[1])] + [f"{head}q{n}(P,{i}), {y}(I,P,V)." for i, y in enumerate(pieces)])
        elif kind == "place":
            out.append(f"{head}{here}, V=P.")
        elif kind == "const":
            out.append(f"{n}(I,P,{x[1]}) :- {here}.")
        elif kind == "step":
            out.extend({"listed": lambda: old.step_rules("step", x[2], a, n, ""), "rich": lambda: rich.step_rules(x[2], a, n), "derived": lambda: deep.step_rules(x[2], a, n), "general": lambda: wide.general_rules(x[2], a, n),
                        "quantity": lambda: deep.derived_rules(x[2], a, n)}[x[1]]())
        elif kind == "bin":
            both, how = f"{parts[0]}(I,P,A), {parts[1]}(I,P,B)", BIN[x[1]]
            if isinstance(how, str):
                out.append(f"{head}{both}, {how}.")
            else:
                out.extend([f"{n}(I,P,1) :- {both}, {how[0]}.", f"{n}(I,P,0) :- {both}, {how[1]}."])
        elif kind == "moved":
            out.extend([f"m{n}({p},{q})." for p, q in enumerate(x[1])] + [f"{head}{here}, m{n}(P,Q), {up}(I,Q,V)."])
        elif kind == "fold":
            _, way, start, test, then, other = x[:6]
            c = parts[0] if parts else a
            end, back = (0, "P-1") if way == "right" else (N - 1, "P+1")
            sign = next(z for z in ("!=", "<=", ">=", "=", "<", ">") if z in test)
            against = test.replace(sign, {"=": "!=", "!=": "=", "<": ">=", ">": "<=", "<=": ">", ">=": "<"}[sign])
            base = f"{c}(I,P,C), {c}(I,{back},L), L>-1000, {n}(I,{back},B)"
            if start.startswith("C>="):
                out.extend([f"{n}(I,{end},1) :- {c}(I,{end},C), {start}.", f"{n}(I,{end},0) :- {c}(I,{end},C), C<{start[3:]}."])
            else:
                out.append(f"{n}(I,{end},V) :- {c}(I,{end},C), C>-1000, V={start}.")
            out.extend([f"{head}{base}, {test}, V={then}."] + ([] if then == other else [f"{head}{base}, {against}, V={other}."]))
            if then == other:
                out[-1] = f"{head}{base}, V={then}."
        elif kind == "if":
            out.extend([f"{head}{parts[0]}(I,P,T), T!=0, {parts[1]}(I,P,V).", f"{head}{parts[0]}(I,P,0), {parts[2]}(I,P,V)."])
        else:
            _, how, w, _, rel, _, _, _ = x
            q, k, v, d = parts
            test = {"any": "", **{f"{z} {c} around": f", (({y})+8)%8<={c}" for z, y in (("next", "K-Q"), ("previous", "Q-K")) for c in (1, 2, 3)}}.get(rel, f", max(K-Q,Q-K)<={rel[-1]}" if rel.startswith("within") else f", K{rel}Q")
            pair = f"{q}(I,P,_), {k}(I,R,_)" if rel == "any" else f"{q}(I,P,Q), {k}(I,R,K)"
            out.append(f"g{n}(I,P,R) :- {pair}{test}{rich.WINDOWS[w][1]}.")
            if how == "count":
                out.append(f"{head}{here}, V = count : {{ g{n}(I,P,_) }}.")
            elif how == "sum":
                out.append(f"{head}{here}, V = sum T : {{ g{n}(I,P,R), {v}(I,R,T) }}.")
            elif how == "distinct":
                out.extend([f"h{n}(I,P,T) :- g{n}(I,P,R), {v}(I,R,T).", f"{head}{here}, V = count : {{ h{n}(I,P,_) }}."])
            else:
                if how == "product":
                    out.extend([f"p{n}(I,P,-1,1) :- g{n}(I,P,_).", f"p{n}(I,P,R,V) :- p{n}(I,P,S,W), R=S+1, g{n}(I,P,R), {v}(I,R,T), V=W*T.",
                                f"p{n}(I,P,R,V) :- p{n}(I,P,S,V), R=S+1, R<8, !g{n}(I,P,R).", f"{head}p{n}(I,P,7,V)."])
                elif how == "average":
                    out.append(f"{head}g{n}(I,P,_), A = sum T : {{ g{n}(I,P,R), {v}(I,R,T) }}, B = count : {{ g{n}(I,P,_) }}, V=A/B.")
                elif how == "nearest":
                    out.append(f"{head}g{n}(I,P,_), V = min T : {{ g{n}(I,P,R), T=max(R-P,P-R) }}.")
                elif how in ("first", "last"):
                    out.append(f"{head}g{n}(I,P,_), R = {'min' if how == 'first' else 'max'} S : {{ g{n}(I,P,S) }}, {v}(I,R,V).")
                else:
                    out.append(f"{head}g{n}(I,P,_), V = {how} T : {{ g{n}(I,P,R), {v}(I,R,T) }}.")
                out.append(f"{head}{d}(I,P,V), !g{n}(I,P,_).")
        return n

    visit = node
    top = node(e)
    return out + [f"{b}(I,P,V) :- {top}(I,P,X), V=((X%10)+10)%10."]


def declared(clauses, given):
    """Declarations for every relation used in the clauses, except the given one."""
    seen = {}
    for c in clauses:
        for name, args in re.findall(r"(\w+)\(([^()]*)\)", c):
            if name != given and name not in ("max", "min", "range"):
                seen.setdefault(name, args.count(",") + 1)
    return [f".decl {n}({', '.join(f'a{i}:number' for i in range(k))})" for n, k in seen.items()]


# --- the search space ------------------------------------------------------------------------------------------------------------
b2 = lambda how, a, b: ("bin", how, a, b)
listed = lambda *s: ("step", "listed", s)
agg = lambda kind, w, q=PLACE, rel="any", k=PLACE, v=OWN, d=const(0): ("agg", kind, w, q, rel, k, v, d)
SCOPE = ("all", "others", "before", "after", "up to here", "from here")
READS = [listed("offset", -1), listed("offset", 1), listed("rotate", 1), listed("rotate", 7), listed("mirror", 0), listed("fixed", 0), listed("fixed", 7)]
FIRST, LAST = READS[-2:]
TOPS = [agg(k, w, d=const(-1 if k == "max" else 10)) for k in ("max", "min") for w in SCOPE]
SUMS = [agg("sum", w) for w in SCOPE]
VARIETY = [agg("distinct", w) for w in SCOPE]
SAME = [agg("count", w, OWN, r, OWN) for r in ("=", "<", ">") for w in ("all", "before", "after")]
HOWMANY = [agg("count", w, const(c - (r == ">")), r, OWN) for w in ("all", "before", "after", "up to here") for r in ("=", ">", "<") for c in range(r == ">", V) if not (r == "<" and c < 2)]
BEST = [agg(end, "all", agg(m, "all", d=const(0)), "=", OWN, PLACE) for m in ("max", "min") for end in ("first", "last")]
SEEN = [agg(end, w, OWN, r, OWN, PLACE, const(-1 if w == "before" else N)) for w, end in (("before", "last"), ("after", "first")) for r in ("=", "!=", "<", ">")]
SEEN += [agg(end, "all", OWN, "=", OWN, PLACE) for end in ("first", "last")]
RUNS = [("step", "quantity", q) for q in deep.DERIVED if q[0] == "rich" and q[1][0] == "scan"]
DENSE = [agg("distinct", "all", OWN, z, OWN) for z in "<>"]
EDGE = [agg(end, w, d=const(c)) for w, end in (("before", "last"), ("after", "first")) for c in (-1, 0, 9, 10)]
RANKS = [("step", "quantity", ("rank", r)) for r in "<>"]
SORTED = [listed("sort up", 0), listed("sort down", 0)]
CONSTS = [const(c) for c in range(V)]
RIGHT = b2("-", const(N - 1), PLACE)
SPLITS = [b2("%", PLACE, const(c)) for c in (2, 3, 4)] + [b2("/", PLACE, const(c)) for c in (2, 3, 4, 5)] + [b2("/", b2("+", PLACE, const(k)), const(c)) for c in (2, 3, 4) for k in range(1, c)] + [b2("%", OWN, const(2)), b2("/", OWN, const(2))]
TURNS = [b2("%", b2("+", b2(how, PLACE, t), const(N)), const(N)) for t in [*(listed("fixed", k) for k in range(N)), OWN, *BEST] for how in "+-"]
POINT = [agg("first", "all", b2("%", OWN, const(N)), "=", PLACE)]
WHOLE = [FIRST, LAST, TOPS[0], TOPS[6], SUMS[0], VARIETY[0], *BEST]
CORE = [OWN, PLACE, RIGHT, b2("*", OWN, const(N)), *CONSTS, *READS, *TOPS, *SUMS, *VARIETY, *SAME, *BEST, *SEEN, *RUNS, *RANKS, *DENSE, *EDGE, *SPLITS, *POINT]
AVERAGES = [agg("average", w) for w in SCOPE]
SHIFTED = [b2("%", b2("+", OWN, const(c)), const(N)) for c in range(1, N)]
HIDDEN = [("if", b2("%", PLACE, const(2)), *z) for z in ((OWN, const(-50)), (const(-50), OWN))]
HALF = b2("/", PLACE, const(4))
JOINED = [b2("+", b2("*", OWN, const(10)), x) for x in (READS[0], READS[1], READS[4], HALF, b2("%", PLACE, const(2)))]
MANY = CORE + JOINED + HOWMANY + TURNS + SORTED + AVERAGES + SHIFTED + HIDDEN
MODS = [b2("%", x, const(m)) for x in [*SUMS, *TOPS[:1], *SAME, *HOWMANY] for m in range(2, V)]
GROUPS = [b2(r, x, const(c)) for x in [OWN, PLACE, *SAME] for r in ("=", "<=") for c in range(V)] + SPLITS + SAME + [b2("*", const(0), OWN)]
SECOND = [PLACE, RIGHT, OWN, b2("-", const(9), OWN)]
QS = [OWN, PLACE, RIGHT, b2("+", PLACE, const(1)), b2("-", PLACE, const(1)), b2("+", PLACE, OWN), b2("-", PLACE, OWN), *CONSTS, *SEEN, b2("+", b2("*", OWN, const(10)), b2("-", const(1), HALF)), *TURNS, *BEST, b2("%", OWN, const(N)), *READS, *SHIFTED] + [b2("-", const(t), OWN) for t in range(4, 15)] + TOPS[:1] + TOPS[6:7] + [b2("-", b2("-", VARIETY[0], const(1)), DENSE[0])]


def composed():
    """Compositions written out one by one: stacks and depths, fills from both sides, three-way comparisons, exchanges, bounded windows."""
    out, sign = [], lambda a, b: b2("-", b2("<", b, a), b2("<", a, b))
    clip = lambda x: b2("max", const(0), b2("min", const(9), x))
    for way, w, end in (("right", "up to here", "last"), ("left", "from here", "first")):
        for low in range(V - 1):
            for high in range(low + 1, V):
                for opens in (b2("<=", OWN, const(low)), b2("<=", const(high), OWN)):
                    closes = b2("<=", const(high), OWN) if opens[2] == OWN else b2("<=", OWN, const(low))
                    depth = ("fold", way, "max(0,C)", "C=L", "max(0,B+C)", "max(0,B+C)", b2("-", opens, closes))
                    out.append(depth)
                    if high == low + 1 or opens[2] == OWN:
                        out += [agg(end, w, depth, "=", ("if", opens, depth, const(-1)), OWN, const(d)) for d in ((0, 9) if high > low + 1 else range(V))]
        for c in range(1, V):
            flag = ("fold", way, f"C>={c}", f"C>={c}", "1-B", "B")
            earlier = agg("last", "before", v=flag) if way == "right" else agg("first", "after", v=flag)
            for on in (flag, earlier, ("if", flag, const(1), earlier)):
                out += [z for d in (*CONSTS, b2("-", const(9), OWN), b2("+", OWN, const(1)), READS[4]) for z in (("if", on, OWN, d), ("if", on, d, OWN))]
    for c in range(1, V):                                                   # missing values filled from the nearest present ones
        for limit, rel, gone in ((const(c - 1), ">", b2("<", OWN, const(c))), (const(c), "<", b2("<=", const(c), OWN)), (const(c), "!=", b2("=", OWN, const(c)))):
            left, right = agg("last", "before", limit, rel, OWN, OWN, const(-1)), agg("first", "after", limit, rel, OWN, OWN, const(-1))
            for how in ("mean", "max", "min", "+", "gap"):
                both = ("if", b2("<", left, const(0)), ("if", b2("<", right, const(0)), OWN, right), ("if", b2("<", right, const(0)), left, b2(how, left, right)))
                out += [("if", gone, both, OWN)]
        for test in (b2("<=", const(c), OWN), b2("<=", OWN, const(c - 1)), b2("=", OWN, const(c))):     # giving to, or taking from, the two sides
            for rel in ("within 1", "next 1 around", "previous 1 around"):
                near = agg("sum", "all", PLACE, rel, PLACE, test)
                out += [f(b2("+", b2(how, OWN, near), b2("*", test, const(k)))) for how in "+-" for k in range(-3, 4) for f in (lambda z: z, clip)]
    others = [*READS, listed("rotate", 4), *TOPS, *BEST, *AVERAGES, *EDGE[:1], *EDGE[4:5], *CONSTS]
    for x in others:                                                        # rising, level or falling; one or two steps towards or away
        for y in (sign(OWN, x), sign(x, OWN)):
            out += [y, b2("+", y, const(1)), b2("+", y, const(2)), b2("*", y, const(9)), clip(b2("+", OWN, y)), b2("+", OWN, y), clip(b2("+", OWN, b2("*", y, const(2))))]
    for near in ("offset", "rotate"):
        l, r = listed(near, -1 % N if near == "rotate" else -1), listed(near, 1)
        out += [b2("+", b2("*", sign(OWN, l), const(k)), sign(OWN, r)) for k in (1, -1, 3)]
    l, r = agg("last", "before", d=OWN), agg("first", "after", d=OWN)
    for x, y in ((l, r), (listed("rotate", 7), listed("rotate", 1))):       # only where both sides agree
        out += [f(b2("+", OWN, b2("*", b2("mean", sign(x, OWN), sign(y, OWN)), const(k)))) for k in (1, -1, 2, -2) for f in (lambda z: z, clip)]
    for x in others:                                                        # how many values lie between the own value and another
        low, high = b2("min", OWN, x), b2("max", OWN, x)
        for w in ("all", "before", "after"):
            count = lambda a, b: b2("max", const(0), b2("-", agg("count", w, b, "<", OWN), agg("count", w, a, "<", OWN)))
            out += [count(b2("+", low, const(1)), high), count(low, b2("+", high, const(1)))]
    whole = [FIRST, LAST, TOPS[0], TOPS[6]] + CONSTS
    for i, x in enumerate(whole):                                           # exchanging two values
        out += [("if", b2("=", OWN, x), y, ("if", b2("=", OWN, y), x, OWN)) for y in whole[i + 1:]]
    for w in ("all", "before", "after"):                                    # the numerically closest other value
        below, above = agg("max", w, OWN, "<", OWN, OWN, const(-100)), agg("min", w, OWN, ">", OWN, OWN, const(200))
        for how in ("<", "<="):
            near = ("if", b2(how, b2("-", above, OWN), b2("-", OWN, below)), above, below)
            exists = agg("count", w, OWN, "!=", OWN)
            out += [("if", exists, near, d) for d in (OWN, const(0), const(9))] + [("if", exists, b2("gap", near, OWN), d) for d in (const(0), const(9))]
    for x in SEEN[:8]:                                                      # everything strictly between here and the last (or next) related value
        before = x[2] == "before"
        for kind in ("max", "min", "sum", "count", "distinct"):
            inside = agg(kind, x[2], x, ">" if before else "<", PLACE)
            out += [("if", b2("=", x, x[7]), d, inside) for d in (const(0), const(9), OWN)] + [("if", b2("=", x, x[7]), d, b2("+", inside, const(1))) for d in (const(0), const(9))]
    first, last = SEEN[8:]
    out += [b2("-", last, first), b2("+", b2("-", last, first), const(1)), b2("-", PLACE, first), b2("-", last, PLACE)]
    return out


def key(first, second, sign):
    """One number that sorts by a group, then a second quantity, then place."""
    return b2("+", b2("*", first, const(sign * 1000)), b2("+", b2("*", second, const(10)), PLACE))


def rank(k):
    return agg("count", "all", k, "<", k)


def fresh(t, seen=None):
    """First index of each distinct stream in [k, ...]."""
    g = torch.Generator(D).manual_seed(4)
    r = torch.randint(-2 ** 62, 2 ** 62, (t[0].numel(),), generator=g, device=D)
    h = torch.cat([(c.flatten(1).long() * r).sum(1) for c in t.split(20000)])
    order = torch.argsort(h, stable=True)
    first = torch.ones_like(h, dtype=torch.bool)
    first[order[1:]] = h[order[1:]] != h[order[:-1]]
    return first.nonzero()[:, 0]


def pool(es, s, memo):
    t = torch.stack([evaluate(e, s, memo) for e in es])
    k = fresh(t)
    return [es[i] for i in k.tolist()], t[k]


def digits(t):
    return (t % V).to(torch.int8)


def comparisons(core, ct, s, memo):
    """Every distinct comparison of two quantities: (streams of 0 and 1, naming function)."""
    hows = ("=", "<", "<=")
    tt = torch.cat([LEVEL[how](ct[:, None], ct[None]).flatten(0, 1).to(torch.int8) for how in hows])
    size, totals = len(core) ** 2, [b2("<=", x, const(t)) for x in SUMS for t in range(V, 45)]
    k = fresh(tt)
    tt, kept = torch.cat([tt[k], pool_values(totals, s, memo).to(torch.int8)]), k.tolist()
    return tt, lambda i: totals[i - len(kept)] if i >= len(kept) else b2(hows[kept[i] // size], core[kept[i] % size // len(core)], core[kept[i] % len(core)])


def all_streams(s):
    """Yield (streams [k, n, place] int8, naming function)."""
    memo = {}
    many, mt = pool(MANY, s, memo)
    core, ct = pool(CORE, s, memo)
    yield digits(torch.cat([mt, pool_values(MODS, s, memo)])), lambda i: (many + MODS)[i]
    # two quantities combined, and the result set against the own value
    for how in FREE:
        for i in range(0, len(many), 40):
            t = LEVEL[how](mt[i:i + 40, None], mt[None])
            yield digits(t.flatten(0, 1)), lambda c, i=i, how=how: b2(how, many[i + c // len(many)], many[c % len(many)])
    tt, test = comparisons(core, ct, s, memo)
    some, st = pool([OWN, *TOPS, *SUMS, *SAME[:3], *READS, *EDGE, *DENSE, *AVERAGES, PLACE], s, memo)
    for how in ("+", "-", "max", "min", "gap"):
        t = LEVEL[how](st[:, None], st[None]).flatten(0, 1)
        o = s.int()[None]
        for j, h in enumerate(("-", "max", "min", "+", "<", "=")):
            yield digits(LEVEL[h](t, o)), lambda c, how=how, h=h: b2(h, b2(how, some[c // len(some)], some[c % len(some)]), OWN)
        yield digits(t.clamp(0, 9)), lambda c, how=how: b2("max", const(0), b2("min", const(9), b2(how, some[c // len(some)], some[c % len(some)])))
    # running values with a memory
    for way in ("right", "left"):
        for start in ("C", "0", "1", *(f"C>={c}" for c in range(1, V))):
            flag = start.startswith("C>=")
            specs = [(way, start, start if flag else t, a, b) for t in (["C=L"] if flag else TESTS) for a in MOVES for b in MOVES if a != b]
            t = fold(specs, s)
            before = torch.cat([t[..., 1:], t[..., -1:] * 0], 2) if way == "left" else torch.cat([t[..., :1] * 0, t[..., :-1]], 2)
            o = s.int()[None]
            yield digits(torch.stack([t, torch.where(t != 0, o, 0), torch.where((t != 0) | (before != 0), o, 0)], 1).flatten(0, 1)), lambda c, specs=specs, way=way: held(("fold", *specs[c // 3]), c % 3, way)
    carries = [("fold", way, f"C*{m}", "C=L", f"C*{m}+B/10", f"C*{m}+B/10") for way in ("right", "left") for m in range(2, V)]
    carries += [("fold", way, f"C%{m}", "C=L", f"(B*{k}+C)%{m}", f"(B*{k}+C)%{m}") for way in ("right", "left") for k in (1, 2, 3, 10) for m in range(2, 12)]
    carries += [b2("/", ("fold", way, "C", "C=L", f"(B%{d})*10+C", f"(B%{d})*10+C"), const(d)) for way in ("right", "left") for d in range(2, V)]
    yield digits(pool_values(carries, s, memo)), lambda i: carries[i]
    # two tests at once
    local = [b2(h, x, y) for x, y in [(OWN, z) for z in (*READS, *EDGE, TOPS[0], TOPS[6], *TOPS[2:4], *TOPS[8:10])] for h in ("<", "=")] + [b2("<", y, OWN) for y in (*READS, *EDGE, *TOPS[2:4], *TOPS[8:10])]
    local, lt = pool(local + [b2("<=", const(c), OWN) for c in range(1, V)] + [b2("<=", OWN, const(c)) for c in range(V - 1)] + SPLITS[:1], s, memo)
    joint = torch.stack([LEVEL["*"](lt[:, None], lt[None]), LEVEL["max"](lt[:, None], lt[None])], 2).flatten(0, 2)
    jk = fresh(joint)
    joint, jk = joint[jk], jk.tolist()
    both_tests = lambda i: b2(("*", "max")[jk[i] % 2], local[jk[i] // 2 // len(local)], local[jk[i] // 2 % len(local)])
    for w in SCOPE:
        m = rich.WINDOW_MASK[rich.WHERE[w]][None, None]
        yield digits(aggregate("sum", m, joint, None)), lambda c, w=w: agg("sum", w, v=both_tests(c))
    fills, et = pool([*CONSTS, *READS, *SORTED], s, memo)
    for i in range(0, len(joint), 1000):
        m, o = joint[i:i + 1000, None] != 0, s.int()[None, None]
        yield digits(torch.stack([torch.where(m, o, et[None]), torch.where(m, et[None], o)], 2).flatten(0, 2)), lambda c, i=i: (
            "if", both_tests(i + c // (2 * len(fills))), *((OWN, fills[c // 2 % len(fills)]) if c % 2 == 0 else (fills[c // 2 % len(fills)], OWN)))
    middle = [b2("max", b2("min", OWN, x), b2("min", y, b2("max", OWN, x))) for i, x in enumerate(some) for y in some[i + 1:]]
    a, b = torch.triu_indices(len(some), len(some), 1, device=D)
    o = s.int()[None]
    yield digits(torch.maximum(torch.minimum(o, st[a]), torch.minimum(st[b], torch.maximum(o, st[a])))), lambda i: middle[i]
    # a choice by one test
    arms, at = pool([*CONSTS, *READS, *SORTED, TOPS[0], TOPS[6], *POINT], s, memo)
    o = s.int()[None, None]
    for i in range(0, len(tt), 1000):
        m = tt[i:i + 1000, None] != 0
        yield digits(torch.stack([torch.where(m, o, at[None]), torch.where(m, at[None], o)], 2).flatten(0, 2)), lambda c, i=i: (
            "if", test(i + c // (2 * len(arms))), *((OWN, arms[c // 2 % len(arms)]) if c % 2 == 0 else (arms[c // 2 % len(arms)], OWN)))
    whole, wt = pool([b2("<=", const(t), listed("fixed", p)) for p in range(N) for t in range(1, V)] + [b2("%", listed("fixed", p), const(2)) for p in range(N)] + [b2(h, x, y) for x in WHOLE for y in WHOLE + CONSTS for h in ("<", "=", "<=")], s, memo)
    views, vt = pool([OWN, READS[2], READS[3], READS[4], *SORTED, *TOPS[4:6], *TOPS[10:12]], s, memo)
    t = torch.where(wt[:, None, None] != 0, vt[None, :, None], vt[None, None])
    yield digits(t.flatten(0, 2)), lambda c: ("if", whole[c // len(views) ** 2], views[c // len(views) % len(views)], views[c % len(views)])
    # attention with computed queries and keys
    qs, qt = pool(QS, s, memo)
    rows, codes = [], []
    g = torch.Generator(D).manual_seed(5)
    r = torch.randint(-2 ** 62, 2 ** 62, (s.shape[0] * N * N,), generator=g, device=D)
    windows = ("all", "before", "after", "others")
    wm = torch.stack([rich.WINDOW_MASK[rich.WHERE[w]] for w in windows])
    both = [(rel, w, i) for rel in ("=", "<", ">") for w in range(4) for i in range(len(qs) + 1)]       # the last query is the key itself
    for rel, w, i in both:
        q = mt if i == len(qs) else qt[i][None]
        m = RELS[rel](mt[:, :, None, :], q[..., None]) & wm[w]
        codes.append((m.flatten(1) * r).sum(1))
    codes = torch.cat(codes)
    order = torch.argsort(codes, stable=True)
    first = torch.ones_like(codes, dtype=torch.bool)
    first[order[1:]] = codes[order[1:]] != codes[order[:-1]]
    rows = first.nonzero()[:, 0]
    rel_of = {"=": 0, "<": 1, ">": 2}
    rel_at, w_at, i_at = (torch.tensor([z[c] if c else rel_of[z[c]] for z in both], device=D) for c in range(3))
    outs = [("first", OWN, OWN), ("first", OWN, const(0)), ("last", OWN, OWN), ("last", OWN, const(0)), ("max", OWN, OWN), ("min", OWN, OWN), ("max", OWN, const(0)), ("min", OWN, const(0)),
            ("sum", OWN, const(0)), ("count", OWN, const(0)), ("distinct", OWN, const(0)), ("first", b2("+", PLACE, const(1)), const(0)), ("last", b2("+", PLACE, const(1)), const(0)),
            ("first", READS[2], OWN), ("last", READS[2], OWN), ("nearest", OWN, const(0)), ("nearest", OWN, const(9))]
    for part in rows.split(1500):
        k_, z = part % len(many), part // len(many)
        q = torch.where((i_at[z] == len(qs))[:, None, None], mt[k_], qt[i_at[z].clamp_max(len(qs) - 1)])
        d = mt[k_][:, :, None, :] - q[..., None]
        rel = rel_at[z][:, None, None, None]
        m = torch.where(rel == 0, d == 0, torch.where(rel == 1, d < 0, d > 0)) & wm[w_at[z]][:, None]
        t = torch.stack([aggregate(kind, m, evaluate(v, s, memo)[None], evaluate(dflt, s, memo)[None]) for kind, v, dflt in outs], 1)

        def name(c, part=part.tolist()):
            code, (kind, v, dflt) = part[c // len(outs)], outs[c % len(outs)]
            rel, w, i = both[code // len(many)]
            k = many[code % len(many)]
            return agg(kind, windows[w], k if i == len(qs) else qs[i], rel, k, v, dflt)
        yield digits(t.flatten(0, 1)), name
    near = [agg(kind, w, OWN, f"within {d}", OWN, v, dflt) for d in (1, 2, 3) for w in ("others", "before", "after") for kind, v, dflt in outs]
    yield digits(pool_values(near, s, memo)), lambda i: near[i]
    # simple attention over a computed quantity
    pairs, pt = pool([b2(h, x, y) for x in some for y in some for h in ("-", "gap", "<", "<=", "=")], s, memo)
    vs, vt = many + pairs, torch.cat([mt, pt])
    masks = [(w, PLACE, "any", PLACE) for w in SCOPE] + [(w, OWN, rel, OWN) for w in ("all", "before", "after", "others") for rel in ("=", "<", ">")]
    masks += [("all", PLACE, rel, PLACE) for rel in RELS if rel.startswith(("within", "next", "previous"))]
    for w, q, rel, k in masks:
        m = (RELS[rel](evaluate(k, s, memo)[:, None, :], evaluate(q, s, memo)[:, :, None]) & rich.WINDOW_MASK[rich.WHERE[w]])[None]
        for kind in ("first", "last", "max", "min", "sum", "average"):
            for dflt in (const(0),) if kind == "sum" or rel.endswith("around") else (const(0), OWN, const(9), TOPS[0], TOPS[6]) if rel in "<>" else (const(0), OWN):
                yield digits(aggregate(kind, m, vt, evaluate(dflt, s, memo)[None])), lambda c, kind=kind, w=w, q=q, rel=rel, k=k, dflt=dflt: agg(kind, w, q, rel, k, vs[c], dflt)
    # rearrangements: sort by group then by a second quantity; within each group; or pack one group and fill the rest
    ks = [key(g, x, sign) for g in GROUPS for x in SECOND for sign in (1, -1)]
    opposed = [key(g, ("if", g, x, b2("-", const(9), x)), sign) for g in GROUPS if g[1] != "*" or g[2] != const(0) for x in (OWN, b2("-", const(9), OWN)) for sign in (1, -1)]
    by = pool_values(opposed, s, memo).argsort(2)
    yield digits(s.int()[None].expand_as(by).gather(2, by)), lambda i: agg("first", "all", PLACE, "=", rank(opposed[i]))
    grouped = [b2("+", k[2], PLACE) for k in opposed]                 # each group sorted its own way, inside the places it held
    own_rank, slot_rank = (torch.zeros_like(by).scatter_(2, z, P.expand_as(by)) for z in (by, pool_values(grouped, s, memo).argsort(2)))
    m = own_rank[:, :, None, :] == slot_rank[..., None]
    yield digits((m * s.int()[None, :, None, :]).sum(3)), lambda i: agg("first", "all", rank(grouped[i]), "=", rank(opposed[i]))
    kt = pool_values(ks, s, memo)
    o = s.int()
    by = kt.argsort(2)
    yield digits(o[None].expand_as(by).gather(2, by)), lambda i: agg("first", "all", PLACE, "=", rank(ks[i]))
    ranks = torch.zeros_like(by).scatter_(2, by, P.expand_as(by))
    slots = ranks[torch.arange(len(ks), device=D) // (2 * len(SECOND)) * (2 * len(SECOND))]             # rank by group, then place
    m = ranks[:, :, None, :] == slots[..., None]
    within = (m * o[None, :, None, :]).sum(3)
    slot = lambda i: agg("first", "all", rank(ks[i // (2 * len(SECOND)) * (2 * len(SECOND))]), "=", rank(ks[i]))
    yield digits(within), slot
    group = pool_values(GROUPS, s, memo).repeat_interleave(2 * len(SECOND), 0) != 0
    yield digits(torch.stack([torch.where(group, within, o), torch.where(group, o, within)], 1).flatten(0, 1)), lambda i: (
        "if", GROUPS[i // 2 // (2 * len(SECOND))], *((slot(i // 2), OWN) if i % 2 == 0 else (OWN, slot(i // 2))))
    up = evaluate(SORTED[0], s, memo)
    yield digits(up[:, deep.PLACES].transpose(0, 1)), lambda i: ("moved", deep.PERMUTES[i][1])
    gs, gt = pool([x for x in GROUPS if x[1] in ("=", "<=")] + [b2("=", b2("%", OWN, const(2)), const(c)) for c in (0, 1)], s, memo)
    turned = [key(b2("=", x, const(0)), PLACE, 1) for x in gs]
    tk = pool_values(turned, s, memo).argsort(2)
    packed = o[None].expand_as(tk).gather(2, tk)
    room = P < gt.sum(2, keepdim=True)
    ct10 = torch.arange(V, device=D)[:, None, None]
    yield digits(torch.where(room[:, None], packed[:, None], ct10[None])).flatten(0, 1), lambda i: (
        "if", b2("<", PLACE, agg("sum", "all", v=gs[i // V])), agg("first", "all", PLACE, "=", rank(turned[i // V])), const(i % V))
    # blocks marked off by a test: turned round, numbered inside; and copying with some values doubled
    marks = GROUPS[:2 * V] + [b2("=", x, const(0)) for x in GROUPS[:2 * V]] + [b2("%", OWN, const(2)), b2("=", b2("%", OWN, const(2)), const(0)), b2("=", OWN, EDGE[0]), b2("<", OWN, EDGE[0]), b2("<", EDGE[0], OWN)]
    marks += [b2("=", b2("=", OWN, EDGE[0]), const(0))]
    blocks = []
    for x in marks:
        since = agg("sum", "up to here", v=x)
        for block in (since, b2("+", b2("*", since, const(2)), x), agg("sum", "from here", v=x)):
            low, high = (agg(k, "all", block, "=", block, PLACE) for k in ("min", "max"))
            blocks += [agg("first", "all", b2("-", b2("+", low, high), PLACE), "=", PLACE), b2("-", PLACE, low), b2("-", high, PLACE), b2("+", b2("-", high, low), const(1))]
            blocks += [agg(k, "all", block, "=", block) for k in ("first", "last", "max", "min", "sum", "count", "distinct")]
        start = b2("+", PLACE, agg("sum", "before", v=x))
        blocks += [agg("last", "all", b2("+", PLACE, const(1)), "<", start)]
        written = agg("last", "all", b2("+", PLACE, const(1)), "<", start)
        fresh_copy = agg("max", "all", b2("+", PLACE, const(1)), "<", start, start)
        blocks += [("if", b2("=", fresh_copy, PLACE), written, y) for y in (const(0),)]
    yield digits(pool_values(blocks, s, memo)), lambda i: blocks[i]
    more = composed()
    for i in range(0, len(more), 2000):
        yield digits(pool_values(more[i:i + 2000], s, memo)), lambda c, i=i: more[i + c]
    # the value (or place) where some quantity is largest or smallest
    for w in ("all", "up to here", "from here"):
        wm1 = rich.WINDOW_MASK[rich.WHERE[w]]
        for m in ("max", "min"):
            top = aggregate(m, wm1[None, None], mt, torch.zeros_like(mt))
            hit = (mt[:, :, None, :] == top[..., None]) & wm1
            for end in ("first", "last"):
                for v in (OWN, PLACE):
                    yield digits(aggregate(end, hit, evaluate(v, s, memo)[None], torch.zeros_like(mt))), lambda c, w=w, m=m, end=end, v=v: agg(end, w, agg(m, w, v=many[c]), "=", many[c], v)
    # keep or replace by whether a related value exists, with any fill
    c10 = torch.arange(V, dtype=torch.int32, device=D)[None, :, None, None]
    for rel in ("=", "<", ">"):
        for w in windows:
            some_one = (RELS[rel](o[None, :, None, :], qt[..., None]) & rich.WINDOW_MASK[rich.WHERE[w]]).any(-1)[:, None]
            both_ways = torch.stack([torch.where(some_one, o[None, None], c10), torch.where(some_one, c10, o[None, None])], 2)
            yield digits(both_ways.flatten(0, 2)), lambda c, rel=rel, w=w: (
                "if", agg("count", w, qs[c // (2 * V)], rel, OWN), *((OWN, const(c // 2 % V)) if c % 2 == 0 else (const(c // 2 % V), OWN)))
    # one selected value for all places, with any default
    for rel in ("=", "<", ">"):
        for kind in ("first", "last", "max", "min"):
            hit = RELS[rel](ct[:, None], torch.arange(V, device=D)[None, :, None, None])
            v = aggregate(kind, hit[..., None, :], o[None, None], o.new_full((1, 1, 1, 1), -1))
            filled = torch.where(v[:, :, None] < 0, torch.arange(V, dtype=torch.int32, device=D)[None, None, :, None, None], v[:, :, None])
            yield digits(filled.expand(-1, -1, -1, -1, N).flatten(0, 2)), lambda c, rel=rel, kind=kind: agg(kind, "all", const(c // V % V), rel, core[c // V ** 2], OWN, const(c % V))
    # reading a computed place
    pivots = [*WHOLE[:2], *BEST] + [agg(end, "all", const(c), ">", OWN, PLACE, const(-1)) for end in ("first", "last") for c in range(V - 1)]
    places = [("if", b2("<=", PLACE, t), b2("-", t, PLACE), PLACE) for t in pivots] + [("if", b2("<=", t, PLACE), b2("-", b2("+", const(N - 1), t), PLACE), PLACE) for t in pivots]
    ends = [const(0), const(N - 1), *BEST]
    places += [("if", b2("=", PLACE, a), b, ("if", b2("=", PLACE, b), a, PLACE)) for a in ends for b in ends if a != b]
    places += [b2("+", b2("*", b2("/", PLACE, const(c)), const(c)), b2("min", b2("-", const(c - 1), b2("%", PLACE, const(c))), b2("-", b2("-", const(N - 1), b2("*", b2("/", PLACE, const(c)), const(c))), b2("%", PLACE, const(c)))))
               for c in (3, 5, 6)]
    reads = [agg("first", "all", x, "=", PLACE) for x in places]
    yield digits(pool_values(reads, s, memo)), lambda i: reads[i]


def held(e, out, way):
    """The running value itself, or the own value while it is on (at this place, or here or at the previous place)."""
    if out == 0:
        return e
    if out == 1:
        return ("if", e, OWN, const(0))
    earlier = agg("last", "before", v=e) if way == "right" else agg("first", "after", v=e)
    return ("if", ("if", e, const(1), earlier), OWN, const(0))


def pool_values(es, s, memo):
    return torch.stack([evaluate(e, s, memo) for e in es])
