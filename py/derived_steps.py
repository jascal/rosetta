"""Sequence steps built on derived quantities (counts, ranks, block positions). Used by recover_derived.py together with rich_steps.

  ("match", query, relation, derived, window, output)   a rich look whose key is a derived quantity of the other place
  ("order", derived, direction)                         the values rearranged by a derived quantity, ties by place
  ("gather", derived, test, c, side, fill)              the values whose derived quantity passes a test, packed to one side
  ("digit", window, property, relation, pick, default)  choose among the digits 0 to 9, not among places
  ("permute", places)                                   a fixed rearrangement: any affine map of the place's three bits
  ("cases", test, joint, test, outcome)                 two simple tests decide between the own value, 0 and 1
  ("near", window, tie, read)                           the place whose value is closest to the own one
  ("pair", derived, derived, how)                       two derived quantities combined
"""
from itertools import product

import torch

import compose_program as old
import rich_steps as rich

N, V, D, P, OFF = old.N, old.V, old.D, rich.P, rich.OFF
ENDS = [(-7, 7), (-7, 0), (0, 7)]
DERIVED = [("feature", f) for f in ("value", "place", "value parity", "place parity", "previous, around", "next, around", "value at mirror", "value at own value")]
DERIVED += [("listed", s) for s in old.RELATED if s[1] in ENDS] + [("listed", s) for s in old.VALUES if s[2] in ENDS]
DERIVED += [("listed", s) for s in old.EXTREMES if s[1] in ENDS] + [("listed", s) for s in old.READS if s in (("fixed", 0), ("fixed", 7), ("offset", -1), ("offset", 1))]
DERIVED += [("rich", ("scan", way, start, cond, "(B+1)%10", other)) for way in ("right", "left") for cond in ("C=L", "C!=L", "C<L", "C>L") for start, other in (("1", "1"), ("0", "B"))]
DERIVED += [("rich", ("blend", inner, how)) for inner in (("offset", -1), ("offset", 1), ("mirror", 0)) for how in ("same", "less", "more")]
DERIVED += [("rank", "<"), ("rank", ">")]
WHICH = {d: i for i, d in enumerate(DERIVED)}

QUERIES = ["place", "place from right", "value", "place plus 1", "0", "1", "2", "3", "itself"]
MATCHES = list(product(QUERIES, ("=", "!=", "<", ">"), DERIVED[1:], ("all", "others", "before", "after")))
TESTS = [("=", c) for c in range(V)] + [("!=", c) for c in range(3)] + [(">=", c) for c in range(2, V)]
GATHERS = [("gather", d, t, c, side, fill) for d in DERIVED for t, c in TESTS for side in ("left", "right", "left, reversed") for fill in ("own", "0")]
ORDERS = [("order", d, way) for d in DERIVED for way in ("up", "down")]
SPANS = ("all", "others", "before", "after", "up to here", "from here")
PROPERTIES = {"absent": "K=0", "once": "K=1", "present": "K>=1", "repeated": "K>=2", "commonest": "K=M", "rarest": "K=M"}
SIDES = {"any": "X>=0", "above": "X>C", "below": "X<C", "not own": "X!=C"}
DIGITS = [("digit", *z) for z in product(SPANS, PROPERTIES, SIDES, ("smallest", "largest", "place-th smallest", "place-th largest", "count", "next up", "next down"), ("own", "0"))]
NEARS = [("near", *z) for z in product(("others", "before", "after"), ("first", "last", "smaller", "larger"), ("value", "place", "gap"))]
HOWS = {"sum": "V=(A+B)%10", "sum less 1": "V=(A+B+9)%10", "minus": "V=(A-B+20)%10", "difference": "V=max(A-B,B-A)", "max": "V=max(A,B)", "min": "V=min(A,B)", "product": "V=(A*B)%10"}
PAIRS = [("pair", a, b, h) for i, a in enumerate(DERIVED) for j, b in enumerate(DERIVED) for h in HOWS if i < j or (h == "minus" and i > j)]


def affine_places():
    out = []
    for cols in product(range(1, N), repeat=3):
        image = [(cols[0] * (p & 1)) ^ (cols[1] * (p >> 1 & 1)) ^ (cols[2] * (p >> 2 & 1)) for p in range(N)]
        if len(set(image)) == N:
            out += [("permute", tuple(q ^ k for q in image)) for k in range(N)]
    return out


PERMUTES = affine_places()
PLACES = torch.tensor([p for _, p in PERMUTES], device=D)

LOCAL = ["value", "previous, around", "next, around", "value at mirror", "first", "last", "largest", "smallest", "largest up to here", "smallest up to here"]
SIMPLE = [(a, r, b) for i, a in enumerate(LOCAL) for b in LOCAL[i + 1:] for r in ("=", "<", ">")]
SIMPLE += [("value", ">=", c) for c in range(1, V)] + [("value", "=", c) for c in range(V)] + [("place", ">=", c) for c in range(1, N)] + [("value parity", "=", 0), ("place parity", "=", 0)]
OUTCOMES = {"1 else 0": ("1", "0"), "own else 0": ("C", "0"), "0 else own": ("0", "C")}
CASES = [("cases", a, j, b, o) for i, a in enumerate(SIMPLE) for b in SIMPLE[i:] for j in ("and", "or", "but not") for o in OUTCOMES]
PLAIN = ORDERS + GATHERS + DIGITS + PERMUTES + NEARS
COMPARE = {"=": torch.eq, "!=": torch.ne, "<": torch.lt, ">": torch.gt, ">=": torch.ge}


def derived(s, only=None):
    """[len(DERIVED), n, place] int16, or some of them."""
    names = DERIVED if only is None else only
    listed = old.steps(s[None].to(torch.int8))[0] if any(d[0] == "listed" for d in names) else None
    out = []
    for kind, step in names:
        if kind == "feature":
            t = rich.FEATURES[step][0](s)
        elif kind == "listed":
            t = listed[old.STEPS.index(step)]
        elif kind == "rich":
            t = rich.apply(step, s.to(torch.int8))
        else:
            ahead = rich.RELATIONS[step](s[:, None, :], s[:, :, None]) | ((s[:, None, :] == s[:, :, None]) & (OFF < 0))
            t = ahead.sum(2)
        out.append(t.to(torch.int16))
    return torch.stack(out)


def match_masks(rows, f, s):
    """rows: list of MATCHES; f: all derived streams -> [m, n, place, other]."""
    q = torch.stack([rich.FEATURES[k][0](s).to(torch.int16) for k in QUERIES[:-1]])
    qi, ri, di, wi = (torch.tensor(z, device=D) for z in zip(*((QUERIES.index(a), "= != < >".split().index(r), WHICH[d], rich.WHERE[w]) for a, r, d, w in rows)))
    key = f[di]
    query = torch.where((qi == len(QUERIES) - 1)[:, None, None], key, q[qi.clamp_max(len(QUERIES) - 2)])
    d = key[:, :, None, :] - query[:, :, :, None]
    r = ri[:, None, None, None]
    return torch.where(r == 0, d == 0, torch.where(r == 1, d != 0, torch.where(r == 2, d < 0, d > 0))) & rich.WINDOW_MASK[wi][:, None]


def order(f, s, way):
    key = f * (1 if way == "up" else -1)
    return s.gather(1, (key.long() * N + P).argsort(1))


def gather(f, s, step):
    _, _, t, c, side, fill = step
    hit = COMPARE[t](f, c)
    rank = hit.cumsum(1) - 1
    total = hit.sum(1, keepdim=True)
    goal = {"left": rank, "right": rank + N - total, "left, reversed": total - 1 - rank}[side]
    out = torch.where(torch.tensor(fill == "own", device=D), s, 0)
    grid = (hit[:, None, :] & (goal[:, None, :] == P[None, :, None]))
    return torch.where(grid.any(2), (grid * s[:, None, :]).sum(2), out)


def gathers(f, s):
    """Every gather, in the order of GATHERS."""
    out = []
    for k in f:
        hit = torch.stack([COMPARE[t](k, c) for t, c in TESTS])
        rank, total = hit.cumsum(2) - 1, hit.sum(2, keepdim=True)
        sides = []
        for goal in (rank, rank + N - total, total - 1 - rank):
            grid = hit[:, :, None, :] & (goal[:, :, None, :] == P[None, None, :, None])
            got, there = (grid * s[None, :, None, :]).sum(3), grid.any(3)
            sides.append(torch.stack([torch.where(there, got, s), torch.where(there, got, 0)], 1))
        out.append(torch.stack(sides, 1).flatten(0, 2).to(torch.int8))
    return torch.cat(out)


def digit(s, step):
    _, w, prop, side, pick, default = step
    m = rich.WINDOW_MASK[rich.WHERE[w]]
    digits = torch.arange(V, device=D)
    tally = ((s[:, None, :, None] == digits) & m[None, :, :, None]).sum(2)
    ok = {"absent": tally == 0, "once": tally == 1, "present": tally >= 1, "repeated": tally >= 2, "commonest": (tally == tally.amax(2, keepdim=True)) & (tally > 0),
          "rarest": (tally > 0) & (tally == torch.where(tally > 0, tally, 99).amin(2, keepdim=True))}[prop]
    ok = ok & {"any": digits >= 0, "above": digits > s[..., None], "below": digits < s[..., None], "not own": digits != s[..., None]}[side]
    if pick == "count":
        return ok.sum(2) % V
    if pick.startswith("next"):                                             # the first one met when counting up (or down) from the own value, around
        step_to = (digits - s[..., None]) % V if pick == "next up" else (s[..., None] - digits) % V
        far = torch.where(ok, step_to, 99)
        return torch.where(ok.any(2), far.argmin(2), s if default == "own" else 0)
    if pick.endswith("largest"):
        rank = ok.flip(2).cumsum(2).flip(2)
    else:
        rank = ok.cumsum(2)
    hit = ok & (rank == (P[None, :, None] + 1 if pick.startswith("place") else 1))
    return torch.where(hit.any(2), hit.to(torch.int8).argmax(2), s if default == "own" else 0)


def near(s, step):
    _, w, tie, read = step
    t, c = s[:, None, :].expand(-1, N, -1), s[:, :, None]
    gap = (t - c).abs().to(torch.int32)
    second = {"first": P.expand_as(gap), "last": (N - 1 - P).expand_as(gap), "smaller": t * N + P, "larger": (V - 1 - t) * N + P}[tie]
    score = torch.where(rich.WINDOW_MASK[rich.WHERE[w]], gap * 1000 + second, 10 ** 6)
    best = score.argmin(2)
    got = {"value": s.gather(1, best), "place": best, "gap": gap.gather(2, best[..., None])[..., 0]}[read]
    return torch.where(score.amin(2) < 10 ** 6, got, s if read == "value" else 0)


def simple(s):
    v = {k: rich.FEATURES[k][0](s) for k in LOCAL[:4]} | {"first": s[:, :1].expand_as(s), "last": s[:, -1:].expand_as(s), "place": P.expand_as(s), "value parity": s % 2,
         "place parity": (P % 2).expand_as(s), "largest": s.amax(1, keepdim=True).expand_as(s), "smallest": s.amin(1, keepdim=True).expand_as(s),
         "largest up to here": s.cummax(1).values, "smallest up to here": s.cummin(1).values}
    return torch.stack([COMPARE[r](v[a], v[b] if isinstance(b, str) else b) for a, r, b in SIMPLE])


def pair_values(a, b):
    return torch.stack([(a + b) % V, (a + b + 9) % V, (a - b + 20) % V, (a - b).abs(), torch.maximum(a, b), torch.minimum(a, b), (a * b) % V], 1)


def all_streams(s):
    """Yield (streams [k, n, place] int8, naming function)."""
    s = s.to(torch.int16)
    f = derived(s)
    byte = lambda ts: torch.stack([t.to(torch.int8) for t in ts])
    yield torch.cat([byte([order(f[WHICH[d]], s, way) for _, d, way in ORDERS]), gathers(f, s), byte([digit(s, d) for d in DIGITS]), s[:, PLACES].transpose(0, 1).to(torch.int8),
                     byte([near(s, n) for n in NEARS])]), lambda i: PLAIN[i]
    b = simple(s)
    i, j = torch.triu_indices(len(SIMPLE), len(SIMPLE), device=D)
    joint = torch.stack([b[i] & b[j], b[i] | b[j], b[i] & ~b[j]], 1).flatten(0, 1)
    yield torch.stack([joint.to(torch.int16), torch.where(joint, s, 0), torch.where(joint, 0, s)], 1).flatten(0, 1).to(torch.int8), lambda i: CASES[i]
    rows = torch.arange(len(DERIVED), device=D)
    for i in range(len(DERIVED)):
        t = pair_values(f[i][None].expand_as(f), f)
        keep = [(i, j, h) for j in range(len(DERIVED)) for h in range(len(HOWS)) if i < j or (h == 2 and i > j)]
        a, h = (torch.tensor([k[c] for k in keep], device=D) for c in (1, 2))
        yield t[rows[a], h].to(torch.int8), lambda k, keep=keep: ("pair", DERIVED[keep[k][0]], DERIVED[keep[k][1]], list(HOWS)[keep[k][2]])
    g = torch.Generator(D).manual_seed(3)
    weight = torch.randint(-2 ** 62, 2 ** 62, (len(s) * N * N,), generator=g, device=D)
    parts = [MATCHES[k:k + 1000] for k in range(0, len(MATCHES), 1000)]
    codes = torch.cat([(match_masks(p, f, s).flatten(1) * weight).sum(1) for p in parts])
    by = torch.argsort(codes, stable=True)
    first = torch.ones_like(codes, dtype=torch.bool)
    first[by[1:]] = codes[by[1:]] != codes[by[:-1]]
    keep = first.nonzero()[:, 0].tolist()
    for k in range(0, len(keep), 500):
        part = [MATCHES[c] for c in keep[k:k + 500]]
        yield rich.look_outputs(match_masks(part, f, s), s).flatten(0, 1), lambda c, part=part: ("match", *part[c // len(rich.OUTPUTS)], rich.OUTPUTS[c % len(rich.OUTPUTS)])


def apply(step, s):
    """One step on [n, place]."""
    out = []
    for b in s.to(torch.int16).split(500):
        kind = step[0]
        if kind == "match":
            f = torch.zeros(len(DERIVED), *b.shape, dtype=torch.int16, device=D)
            f[WHICH[step[3]]] = derived(b, [step[3]])[0]
            out.append(rich.look_outputs(match_masks([step[1:5]], f, b), b, step[5])[0])
        elif kind == "order":
            out.append(order(derived(b, [step[1]])[0], b, step[2]))
        elif kind == "gather":
            out.append(gather(derived(b, [step[1]])[0], b, step))
        elif kind == "digit":
            out.append(digit(b, step))
        elif kind == "permute":
            out.append(b[:, list(step[1])])
        elif kind == "near":
            out.append(near(b, step))
        elif kind == "pair":
            x, y = derived(b, [step[1], step[2]])
            out.append(pair_values(x[None], y[None])[0, list(HOWS).index(step[3])])
        else:
            t = simple(b)
            x, y = t[SIMPLE.index(step[1])], t[SIMPLE.index(step[3])]
            j = {"and": x & y, "or": x | y, "but not": x & ~y}[step[2]]
            yes, no = OUTCOMES[step[4]]
            value = {"1": 1, "0": 0, "C": b}
            out.append(torch.where(j, value[yes], value[no]))
    return torch.cat([o.to(torch.int8) for o in out])


def derived_rules(d, a, b):
    kind, step = d
    if kind == "feature":
        return [f"{b}(I,P,X) :- {rich.body(step, a)}."]
    if kind == "listed":
        return old.step_rules("step", step, a, b, "")
    if kind == "rich":
        return rich.step_rules(step, a, b)
    return [f"{b}(I,P,V) :- {a}(I,P,C), A = count : {{ {a}(I,_,T), T{step}C }}, B = count : {{ {a}(I,R,T), T=C, R<P }}, V=A+B."]


def step_rules(step, a, b):
    kind = step[0]
    f = f"f{b}"
    if kind == "pair":
        return derived_rules(step[1], a, f) + derived_rules(step[2], a, f"z{b}") + [f"{b}(I,P,V) :- {f}(I,P,A), z{b}(I,P,B), {HOWS[step[3]]}."]
    if kind == "permute":
        return [f"m{b}({p},{q})." for p, q in enumerate(step[1])] + [f"{b}(I,P,V) :- {a}(I,P,_), m{b}(P,Q), {a}(I,Q,V)."]
    if kind == "order":
        sign = "<" if step[2] == "up" else ">"
        return derived_rules(step[1], a, f) + [f"{b}(I,Q,V) :- {a}(I,P,V), {f}(I,P,K), A = count : {{ {f}(I,_,T), T{sign}K }}, B = count : {{ {f}(I,R,T), T=K, R<P }}, Q=A+B."]
    if kind == "gather":
        _, d, t, c, side, fill = step
        place = {"left": f"Q = count : {{ h{b}(I,R), R<P }}", "right": f"A = count : {{ h{b}(I,R), R>P }}, Q=7-A", "left, reversed": f"Q = count : {{ h{b}(I,R), R>P }}"}[side]
        return derived_rules(d, a, f) + [f"h{b}(I,P) :- {f}(I,P,K), K{t}{c}.", f"g{b}(I,Q,V) :- h{b}(I,P), {a}(I,P,V), {place}.", f"{b}(I,P,V) :- g{b}(I,P,V).",
                                         f"{b}(I,P,{'C' if fill == 'own' else 0}) :- {a}(I,P,{'C' if fill == 'own' else '_'}), !g{b}(I,P,_)."]
    if kind == "digit":
        _, w, prop, side, pick, default = step
        out = [f"d{b}(X) :- X = range(0,{V}).", f"t{b}(I,P,X,K) :- {a}(I,P,_), d{b}(X), K = count : {{ {a}(I,R,X){rich.WINDOWS[w][1]} }}."]
        most = {"commonest": f", M = max J : {{ t{b}(I,P,_,J) }}, M>0", "rarest": f", M = min J : {{ t{b}(I,P,_,J), J>0 }}"}.get(prop, "")
        out += [f"o{b}(I,P,X) :- t{b}(I,P,X,K), {a}(I,P,C), C>=0{most}, {PROPERTIES[prop]}, {SIDES[side]}."]
        if pick == "count":
            return out + [f"{b}(I,P,V) :- {a}(I,P,_), S = count : {{ o{b}(I,P,_) }}, V=S%10."]
        if pick.startswith("next"):
            gap = "(X-C+10)%10" if pick == "next up" else "(C-X+10)%10"
            return out + [f"g{b}(I,P,X,J) :- o{b}(I,P,X), {a}(I,P,C), J={gap}.", f"{b}(I,P,V) :- g{b}(I,P,V,J), J = min Z : {{ g{b}(I,P,_,Z) }}.",
                          f"{b}(I,P,{'C' if default == 'own' else 0}) :- {a}(I,P,{'C' if default == 'own' else '_'}), !g{b}(I,P,_,_)."]
        sign = ">" if pick.endswith("largest") else "<"
        nth = "P" if pick.startswith("place") else "0"
        return out + [f"g{b}(I,P,X) :- o{b}(I,P,X), J = count : {{ o{b}(I,P,Y), Y{sign}X }}, J={nth}.", f"{b}(I,P,V) :- g{b}(I,P,V).",
                      f"{b}(I,P,{'C' if default == 'own' else 0}) :- {a}(I,P,{'C' if default == 'own' else '_'}), !g{b}(I,P,_)."]
    if kind == "near":
        _, w, tie, read = step
        second = {"first": "R", "last": "7-R", "smaller": "T*8+R", "larger": "(9-T)*8+R"}[tie]
        value = {"value": "T", "place": "R", "gap": "S/1000"}[read]
        out = [f"g{b}(I,P,R,T,S) :- {a}(I,P,C), {a}(I,R,T){rich.WINDOWS[w][1]}, S=max(T-C,C-T)*1000+{second}.",
               f"{b}(I,P,V) :- g{b}(I,P,R,T,S), S = min Z : {{ g{b}(I,P,_,_,Z) }}, V={value}."]
        return [r.replace("R,T,S), S = min", {"value": "_,T,S", "place": "R,_,S", "gap": "_,_,S"}[read] + "), S = min") for r in out] + [
            f"{b}(I,P,{'C' if read == 'value' else 0}) :- {a}(I,P,{'C' if read == 'value' else '_'}), !g{b}(I,P,_,_,_)."]
    if kind == "cases":
        _, x, joint, y, outcome = step
        out = [r for n, t in (("x", x), ("y", y)) for r in simple_rule(t, a, f"{n}{b}")]
        out += {"and": [f"j{b}(I,P) :- x{b}(I,P), y{b}(I,P)."], "or": [f"j{b}(I,P) :- x{b}(I,P).", f"j{b}(I,P) :- y{b}(I,P)."], "but not": [f"j{b}(I,P) :- x{b}(I,P), !y{b}(I,P)."]}[joint]
        yes, no = OUTCOMES[outcome]
        return out + [f"{b}(I,P,V) :- {a}(I,P,C), C>=0, j{b}(I,P), V={yes}.", f"{b}(I,P,V) :- {a}(I,P,C), C>=0, !j{b}(I,P), V={no}."]
    _, q, r, d, w, o = step                                                 # match: the look of rich_steps with other query and key relations
    look = rich.step_rules(("look", "here", "value", r, "value", w, o), a, b)
    query = derived_rules(d, a, f"q{b}") if q == "itself" else [f"q{b}(I,P,X) :- {rich.body(q, a)}."]
    return derived_rules(d, a, f"k{b}") + query + look[2:]


def simple_rule(test, a, b):
    whole = {"largest": ("max", ""), "smallest": ("min", ""), "largest up to here": ("max", ", R<=P"), "smallest up to here": ("min", ", R<=P")}
    parts = []
    x, r, y = test
    for name, out in ((x, "X"), (y, "Y")):
        if not isinstance(name, str):
            parts.append(f"{out}={name}")
        elif name in whole:
            parts.append(f"{a}(I,P,_), {out} = {whole[name][0]} T : {{ {a}(I,R,T){whole[name][1]} }}")
        elif name in ("first", "last"):
            parts.append(f"{a}(I,P,_), {a}(I,{0 if name == 'first' else 7},{out})")
        else:
            text = rich.body(name, a)
            parts.append(text.replace("X", out).replace("(I,P,C)", f"(I,P,C{out})").replace("=C", f"=C{out}"))
    return [f"{b}(I,P) :- {', '.join(parts)}, X{r}Y."]




def program(step, a, b):
    """(declarations, clauses): helper relations are declared from their use, so nothing can be missed."""
    import re
    clauses = step_rules(step, a, b)
    seen = {}
    for c in clauses:
        for name, args in re.findall(r"(\w+)\(([^()]*)\)", c):
            if name != a and name not in ("max", "min", "range"):
                seen.setdefault(name, args.count(",") + 1)
    return [f".decl {n}({', '.join(f'a{i}:number' for i in range(k))})" for n, k in seen.items()], clauses
