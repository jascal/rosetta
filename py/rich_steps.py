"""A richer language of sequence steps, for programs whose operations are on nobody's list. Used by recover_shortlisted.py.

Families, each a tuple whose first element names it:
  ("look", side, query, relation, key, window, output)  attention-like: P looks at the places R in a window where query relates to key
  ("scan", direction, start, condition, then, else)     a running value rebuilt place by place from the own value and its neighbour's result
  ("climb", direction, relation)                        the longest chain of related values ending here
  ("blend", step of compose_program, how)               the own value combined with the result of a listed step, or with the place
"""
from functools import lru_cache

import torch

import compose_program as old

N, V, D = old.N, old.V, old.D
NONE = -99
P = torch.arange(N, device=D)

# feature name -> (tensor from stream s [n, place], Datalog body giving X at place P of stream A)
FEATURES = {
    "value": (lambda s: s, "A(I,P,X)"),
    "place": (lambda s: P.expand_as(s), "A(I,P,_), X=P"),
    "place from right": (lambda s: (N - 1 - P).expand_as(s), "A(I,P,_), X=7-P"),
    "next, around": (lambda s: s.roll(-1, 1), "A(I,P,_), A(I,(P+1)%8,X)"),
    "previous, around": (lambda s: s.roll(1, 1), "A(I,P,_), A(I,(P+7)%8,X)"),
    "next": (lambda s: torch.where(P < N - 1, s.roll(-1, 1), NONE), "A(I,P,_), A(I,P+1,X)"),
    "previous": (lambda s: torch.where(P > 0, s.roll(1, 1), NONE), "A(I,P,_), A(I,P-1,X)"),
    "pair with next, around": (lambda s: s * 10 + s.roll(-1, 1), "A(I,P,C), A(I,(P+1)%8,E), X=C*10+E"),
    "pair with next": (lambda s: torch.where(P < N - 1, s * 10 + s.roll(-1, 1), NONE), "A(I,P,C), A(I,P+1,E), X=C*10+E"),
    "value mod 8": (lambda s: s % N, "A(I,P,C), X=C%8"),
    "value at mirror": (lambda s: s.flip(1), "A(I,P,_), A(I,7-P,X)"),
    "value at own value": (lambda s: s.gather(1, (s % N).long()), "A(I,P,C), A(I,C%8,X)"),
    "value parity": (lambda s: s % 2, "A(I,P,C), X=C%2"),
    "place plus value mod 8": (lambda s: (P + s) % N, "A(I,P,C), X=(P+C)%8"),
}
KEYS = list(FEATURES)
FEATURES |= {
    "value mod 8 from right": (lambda s: N - 1 - s % N, "A(I,P,C), X=7-C%8"),
    "place minus value mod 8": (lambda s: (P - s) % N, "A(I,P,C), X=(P-C+16)%8"),
    "value plus 1": (lambda s: s + 1, "A(I,P,C), X=C+1"),
    "value minus 1": (lambda s: s - 1, "A(I,P,C), X=C-1"),
    "9 minus value": (lambda s: 9 - s, "A(I,P,C), X=9-C"),
    "pair reversed": (lambda s: s.roll(-1, 1) * 10 + s, "A(I,P,C), A(I,(P+1)%8,E), X=E*10+C"),
    "place parity": (lambda s: (P % 2).expand_as(s), "A(I,P,_), X=P%2"),
    "first value": (lambda s: s[:, :1].expand_as(s), "A(I,P,_), A(I,0,X)"),
    "last value": (lambda s: s[:, -1:].expand_as(s), "A(I,P,_), A(I,7,X)"),
}
FEATURES |= {f"place plus {k}": (lambda s, k=k: (P + k).expand_as(s), f"A(I,P,_), X=P+{k}") for k in (1, 2, 3)}
for end, col in (("first", 0), ("last", 7)):
    FEATURES[f"place plus {end} value mod 8"] = (lambda s, c=col: (P + s[:, c:c + 1]) % N, f"A(I,P,_), A(I,{col},C), X=(P+C)%8")
    FEATURES[f"place minus {end} value mod 8"] = (lambda s, c=col: (P - s[:, c:c + 1]) % N, f"A(I,P,_), A(I,{col},C), X=(P-C+16)%8")
FEATURES |= {str(c): (lambda s, c=c: torch.full_like(s, c), f"A(I,P,_), X={c}") for c in range(V)}
NAMES = list(FEATURES)

RELATIONS = {"=": torch.eq, "!=": torch.ne, "<": torch.lt, ">": torch.gt, "<=": torch.le, ">=": torch.ge}        # key versus query
OFF = P[None, :] - P[:, None]
WINDOWS = {"all": (OFF > -9, ""), "others": (OFF != 0, ", R!=P"), "before": (OFF < 0, ", R<P"), "after": (OFF > 0, ", R>P"), "up to here": (OFF <= 0, ", R<=P"),
           "from here": (OFF >= 0, ", R>=P"), "two before": ((OFF < 0) & (OFF >= -2), ", R<P, R>=P-2"), "two after": ((OFF > 0) & (OFF <= 2), ", R>P, R<=P+2")}
FILTERS = [(side, q, r, k, w) for w in WINDOWS for side, qs in (("here", NAMES), ("there", KEYS)) for q in qs for r in RELATIONS for k in KEYS
           if not (side == "there" and KEYS.index(q) >= KEYS.index(k))]
WHERE = {w: i for i, w in enumerate(WINDOWS)}
WINDOW_MASK = torch.stack([m for m, _ in WINDOWS.values()])
TABLE = torch.tensor([(side == "there", NAMES.index(q), list(RELATIONS).index(r), NAMES.index(k), WHERE[w]) for side, q, r, k, w in FILTERS], device=D)

READS = ["value", "next, around", "previous, around", "place"]
OUTPUTS = [(pick, v, d) for v in READS for pick in ("first", "last", "second first", "second last") for d in ("own", "0")]
OUTPUTS += [(pick, "value", d) for pick in ("largest", "smallest") for d in ("own", "0")]
OUTPUTS += [(o,) for o in ("count", "sum", "distinct", "range", "exists")]
OUTPUTS += [("keep if any", c) for c in range(V)] + [("keep if none", c) for c in range(V)]


@lru_cache(1)
def no_filter():
    return torch.zeros(0, dtype=torch.long, device=D)


def filter_masks(rows, s):
    """rows [m, 5] of TABLE, s [n, place] -> [m, n, place, other place]."""
    f = torch.stack([FEATURES[k][0](s) for k in NAMES])
    q, k = f[rows[:, 1]], f[rows[:, 3]][:, :, None, :]
    q = torch.where(rows[:, 0, None, None, None] > 0, q[:, :, None, :], q[:, :, :, None])
    ok = (k != NONE) & (q != NONE) & WINDOW_MASK[rows[:, 4]][:, None]
    d = k - q
    r = rows[:, 2, None, None, None]
    return ok & torch.where(r == 0, d == 0, torch.where(r == 1, d != 0, torch.where(r == 2, d < 0, torch.where(r == 3, d > 0, torch.where(r == 4, d <= 0, d >= 0)))))


def look_outputs(m, s, which=None):
    """[m, n, place, other], [n, place] -> [m, len(OUTPUTS), n, place] int8 (which: one output only)."""
    own, zero = s[None].expand(len(m), -1, -1), torch.zeros((), dtype=torch.int16, device=D)
    left = m.cumsum(3, dtype=torch.int16)
    size = left[..., -1]
    some = size > 0
    out = {}
    place = {"first": m & (left == 1), "second first": m & (left == 2), "last": m & (left == size[..., None]), "second last": m & (left == size[..., None] - 1)}
    reads = {v: FEATURES[v][0](s).to(torch.int16) for v in READS}
    for pick, hit in place.items():
        there, at = hit.any(3), hit.to(torch.int8).argmax(3)
        for v in READS:
            got = reads[v][None].expand(len(m), -1, -1).gather(2, at)
            out[pick, v, "own"] = torch.where(there, got, own)
            out[pick, v, "0"] = torch.where(there, got, zero)
    t = s[None, :, None, :]
    top, low = torch.where(m, t, -1).amax(3), torch.where(m, t, 99).amin(3)
    for name, got in (("largest", top), ("smallest", low)):
        out[name, "value", "own"] = torch.where(some, got, own)
        out[name, "value", "0"] = torch.where(some, got, zero)
    out["count",] = size
    out["sum",] = torch.where(m, t, zero).sum(3, dtype=torch.int16) % V
    out["distinct",] = sum((m & (t == v)).any(3).to(torch.int16) for v in range(V))
    out["range",] = torch.where(some, top - low, zero)
    out["exists",] = some.to(torch.int16)
    for c in range(V):
        out["keep if any", c] = torch.where(some, own, zero + c)
        out["keep if none", c] = torch.where(some, zero + c, own)
    if which is not None:
        return out[which].to(torch.int8)
    return torch.stack([out[o] for o in OUTPUTS], 1).to(torch.int8)


CONDITIONS = {"C=L": lambda c, l, b: c == l, "C!=L": lambda c, l, b: c != l, "C<L": lambda c, l, b: c < l, "C>L": lambda c, l, b: c > l, "C<=L": lambda c, l, b: c <= l,
              "C>=L": lambda c, l, b: c >= l, "C<B": lambda c, l, b: c < b, "C>B": lambda c, l, b: c > b, "C=B": lambda c, l, b: c == b, "C%2=0": lambda c, l, b: c % 2 == 0,
              "C%2=L%2": lambda c, l, b: c % 2 == l % 2}
CONDITIONS |= {f"C={k}": (lambda c, l, b, k=k: c == k) for k in range(V)} | {f"C>={k}": (lambda c, l, b, k=k: c >= k) for k in range(1, V)}
UPDATES = {"B": lambda c, b: b, "(B+1)%10": lambda c, b: (b + 1) % V, "(B+C)%10": lambda c, b: (b + c) % V, "C": lambda c, b: c, "max(B-C,C-B)": lambda c, b: (b - c).abs(),
           "0": lambda c, b: b * 0, "1": lambda c, b: b * 0 + 1, "(B+9)%10": lambda c, b: (b - 1) % V, "max(0,B-1)": lambda c, b: (b - 1).clamp_min(0), "(B*C)%10": lambda c, b: (b * c) % V}
STARTS = {"C": lambda c: c, "0": lambda c: c * 0, "1": lambda c: c * 0 + 1}
SCANS = [("scan", way, start, cond, then, other) for way in ("right", "left") for start in STARTS for cond in CONDITIONS for then in UPDATES for other in UPDATES if then != other]
CLIMBS = [("climb", way, r) for way in ("right", "left") for r in RELATIONS]
HOWS = {"max": "V=max(C,E)", "min": "V=min(C,E)", "sum": "V=(C+E)%10", "difference": "V=max(C-E,E-C)", "minus": "V=(C-E+10)%10", "from": "V=(E-C+10)%10", "product": "V=(C*E)%10",
        "same": None, "less": None, "more": None}
BLENDS = [("blend", inner, how) for inner in old.STEPS + ["place"] for how in HOWS]


def scans(s, one=None):
    """Every scan over s, or one of them: [k, n, place]."""
    s = s.to(torch.int16)
    out = []
    for way in ("right", "left") if one is None else (one[1],):
        t = s if way == "right" else s.flip(1)
        starts = STARTS if one is None else {one[2]: STARTS[one[2]]}
        combos = [(c, a, b) for c in CONDITIONS for a in UPDATES for b in UPDATES if a != b] if one is None else [one[3:]]
        conds, ups = list(dict.fromkeys(c for c, _, _ in combos)), list(dict.fromkeys(u for _, a, b in combos for u in (a, b)))
        ic, ia, ib = (torch.tensor(z, device=D) for z in ([conds.index(c) for c, _, _ in combos], [ups.index(a) for _, a, _ in combos], [ups.index(b) for _, _, b in combos]))
        for start in starts.values():
            b = start(t[:, 0])[None].expand(len(combos), -1)
            track = [b]
            row = torch.arange(len(combos), device=D)
            for p in range(1, N):
                c, l = t[:, p][None], t[:, p - 1][None]
                test = torch.stack([CONDITIONS[k](c, l, b).expand_as(b) for k in conds])[ic, row]
                new = torch.stack([UPDATES[k](c, b).expand_as(b) for k in ups])
                b = torch.where(test, new[ia, row], new[ib, row])
                track.append(b)
            r = torch.stack(track, 2)
            out.append(r if way == "right" else r.flip(2))
    return torch.cat(out).to(torch.int8)


def climb(s, way, r):
    t = s if way == "right" else s.flip(1)
    best = torch.ones_like(t)
    for p in range(1, N):
        ok = RELATIONS[r](t[:, :p], t[:, p:p + 1])
        best[:, p] = 1 + torch.where(ok, best[:, :p], 0).amax(1)
    return (best if way == "right" else best.flip(1)).to(torch.int8)


def blends(s):
    inner = torch.cat([old.steps(s[None])[0], P.to(torch.int8).expand(1, *s.shape)]).to(torch.int16)
    c, e = s[None].to(torch.int16), inner
    return torch.stack([torch.maximum(c, e), torch.minimum(c.expand_as(e), e), (c + e) % V, (c - e).abs(), (c - e) % V, (e - c) % V, (c * e) % V,
                        (c == e).to(torch.int16), (c < e).to(torch.int16), (c > e).to(torch.int16)], 1).flatten(0, 1).to(torch.int8)


def all_streams(s):
    """Yield (streams [k, n, place], naming function) for every step on s [n, place]; looks with equal masks are tried once."""
    rest = SCANS + CLIMBS + BLENDS
    t = torch.cat([scans(s), torch.stack([climb(s, *c[1:]) for c in CLIMBS]), blends(s)])
    yield t, lambda i: rest[i]
    s = s.to(torch.int16)
    g = torch.Generator(D).manual_seed(2)
    weight = torch.randint(-2 ** 62, 2 ** 62, (len(s) * N * N,), generator=g, device=D)
    codes = torch.cat([(filter_masks(rows, s).flatten(1) * weight).sum(1) for rows in TABLE.split(2000)])
    order = torch.argsort(codes, stable=True)
    first = torch.ones_like(codes, dtype=torch.bool)
    first[order[1:]] = codes[order[1:]] != codes[order[:-1]]
    keep = first.nonzero()[:, 0]
    for part in keep.split(500):
        yield look_outputs(filter_masks(TABLE[part], s), s).flatten(0, 1), lambda i, part=part: ("look", *FILTERS[int(part[i // len(OUTPUTS)])], OUTPUTS[i % len(OUTPUTS)])


def apply(step, s):
    """One step on [n, place]."""
    if step[0] == "scan":
        return scans(s, step)[0]
    if step[0] == "climb":
        return climb(s, *step[1:])
    if step[0] == "blend":
        i = BLENDS.index(step)
        return torch.cat([blends(b)[i] for b in s.split(500)])
    rows = TABLE[FILTERS.index(step[1:6])][None]
    return torch.cat([look_outputs(filter_masks(rows, b), b, step[6])[0] for b in s.to(torch.int16).split(2000)])


def body(feature, a, place="P", out="X"):
    """Datalog body for a feature of stream a at a place."""
    return FEATURES[feature][1].replace("A(", f"{a}(")


def step_rules(step, a, b):
    """Clauses for stream b from stream a. Helper relations end in the name of b."""
    kind = step[0]
    if kind == "climb":
        _, way, r = step
        return [f"n{b}(I,P,1) :- {a}(I,P,_).", f"n{b}(I,P,K+1) :- n{b}(I,R,K), {a}(I,R,T), {a}(I,P,C), R{'<' if way == 'right' else '>'}P, T{r}C.",
                f"{b}(I,P,V) :- {a}(I,P,_), V = max K : {{ n{b}(I,P,K) }}."]
    if kind == "scan":
        _, way, start, cond, then, other = step
        end, back = (0, "P-1") if way == "right" else (N - 1, "P+1")
        flip = {"=": "!=", "!=": "=", "<": ">=", ">": "<=", "<=": ">", ">=": "<"}
        sign = next(k for k in ("!=", "<=", ">=", "=", "<", ">") if k in cond)
        opposite = cond.replace(sign, flip[sign])
        base = f"{a}(I,P,C), {a}(I,{back},L), {b}(I,{back},B), L>=0"
        return [f"{b}(I,{end},V) :- {a}(I,{end},C), C>=0, V={start}.", f"{b}(I,P,V) :- {base}, {cond}, V={then}.", f"{b}(I,P,V) :- {base}, {opposite}, V={other}."]
    if kind == "blend":
        _, inner, how = step
        out = [f"e{b}(I,P,P) :- {a}(I,P,_)."] if inner == "place" else old.step_rules("step", inner, a, f"e{b}", "")
        both = f"{a}(I,P,C), e{b}(I,P,E)"
        if HOWS[how]:
            return out + [f"{b}(I,P,V) :- {both}, {HOWS[how]}."]
        yes, no = {"same": ("C=E", "C!=E"), "less": ("C<E", "C>=E"), "more": ("C>E", "C<=E")}[how]
        return out + [f"{b}(I,P,1) :- {both}, {yes}.", f"{b}(I,P,0) :- {both}, {no}."]
    _, side, q, r, k, w, o = step
    out = [f"q{b}(I,P,X) :- {body(q, a)}.", f"k{b}(I,P,X) :- {body(k, a)}.",
           f"g{b}(I,P,R) :- {a}(I,P,_), q{b}(I,{'P' if side == 'here' else 'R'},X), k{b}(I,R,Y), Y{r}X{WINDOWS[w][1]}."]
    keep = f"{b}(I,P,C) :- {a}(I,P,C)"
    if o[0] in ("keep if any", "keep if none"):
        yes, no = (f"g{b}(I,P,_)", f"!g{b}(I,P,_)") if o[0] == "keep if any" else (f"!g{b}(I,P,_)", f"g{b}(I,P,_)")
        return out + [f"{keep}, {yes}.", f"{b}(I,P,{o[1]}) :- {a}(I,P,_), {no}."]
    if o[0] == "exists":
        return out + [f"{b}(I,P,1) :- g{b}(I,P,_).", f"{b}(I,P,0) :- {a}(I,P,_), !g{b}(I,P,_)."]
    if o[0] == "count":
        return out + [f"{b}(I,P,V) :- {a}(I,P,_), V = count : {{ g{b}(I,P,_) }}."]
    if o[0] == "sum":
        return out + [f"{b}(I,P,V) :- {a}(I,P,_), S = sum T : {{ g{b}(I,P,R), {a}(I,R,T) }}, V=S%10."]
    if o[0] == "distinct":
        return out + [f"h{b}(I,P,T) :- g{b}(I,P,R), {a}(I,R,T).", f"{b}(I,P,V) :- {a}(I,P,_), V = count : {{ h{b}(I,P,_) }}."]
    if o[0] == "range":
        inner = f"{{ g{b}(I,P,R), {a}(I,R,T) }}"
        return out + [f"{b}(I,P,V) :- g{b}(I,P,_), A = max T : {inner}, B = min T : {inner}, V=A-B.", f"{b}(I,P,0) :- {a}(I,P,_), !g{b}(I,P,_)."]
    pick, v, default = o
    if pick in ("largest", "smallest"):
        out += [f"h{b}(I,P,V) :- g{b}(I,P,_), V = {'max' if pick == 'largest' else 'min'} T : {{ g{b}(I,P,R), {a}(I,R,T) }}."]
    else:
        sign, skip = "<" if "first" in pick else ">", int(pick.startswith("second"))
        out += [f"v{b}(I,P,X) :- {body(v, a)}.", f"h{b}(I,P,V) :- g{b}(I,P,R), v{b}(I,R,V), {skip} = count : {{ g{b}(I,P,Q), Q{sign}R }}."]
    return out + [f"{b}(I,P,V) :- h{b}(I,P,V).", f"{b}(I,P,{'C' if default == 'own' else 0}) :- {a}(I,P,{'C' if default == 'own' else '_'}), !h{b}(I,P,_)."]


def declarations(b):
    return [f".decl {n}{b}(i:number, p:number, v:number)" for n in ("", "q", "k", "g", "v", "h", "n", "e")]
