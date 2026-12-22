"""A general sequence step: select positions by a condition, then order and pick, or summarise. Used by recover_unlisted.py.

A step is (window, relation, output, default). Row P looks at positions R in the window whose value T relates to the own value C.
Every step has a tensor meaning (general) and a Datalog meaning (general_rules); tests/test_recover_unlisted.py compares them.
"""
import torch

N, V = 8, 10
D = "cuda" if torch.cuda.is_available() else "cpu"
P = torch.arange(N, device=D)
OFF = P[None, :] - P[:, None]

WINDOWS = {}                                                                # name -> (lowest offset, highest offset, own position included)
for own in (True, False):
    tail = "" if own else " others"
    WINDOWS |= {"all" + tail: (-7, 7, own), "before" + tail: (-7, 0, own), "after" + tail: (0, 7, own)}
    for k in (1, 2, 3):
        WINDOWS |= {f"previous {k}" + tail: (-k, 0, own), f"next {k}" + tail: (0, k, own), f"within {k}" + tail: (-k, k, own)}
MASK = torch.stack([(OFF >= a) & (OFF <= b) & (own | (OFF != 0)) for a, b, own in WINDOWS.values()])

RELATIONS = {"any": "T>=0", "equal": "T=C", "different": "T!=C", "smaller": "T<C", "larger": "T>C", "one apart": "(T=C+1; T=C-1)",
             "even": "T%2=0", "odd": "T%2=1", "same parity": "T%2=C%2", "same side": "R%2=P%2"}
RELATIONS |= {f"is {c}": f"T={c}" for c in range(V)} | {f"at least {c}": f"T>={c}" for c in range(1, V)} | {f"below {c}": f"T<{c}" for c in range(2, V)}

PICKS = [f"{end} {k}" for end in ("first", "last") for k in (1, 2, 3)]      # k-th selected position from the left or right
PICKS += [f"{end} {k}" for end in ("largest", "smallest") for k in (1, 2, 3)] + ["middle"]
SUMMARIES = ["count", "sum", "range", "distinct", "commonest", "place of first", "place of last", "distance to first", "distance to last",
             "place of largest", "place of smallest", "last place of largest", "last place of smallest"]
OUTPUTS = [(p, d) for p in PICKS for d in ("own", 0)] + [(s, 0) for s in SUMMARIES]
STEPS = [(w, r, o, d) for w in WINDOWS for r in RELATIONS for o, d in OUTPUTS]


def relation_masks(s):
    """[n, position] -> [relation, n, position, other position]."""
    t, c = s[:, None, :], s[:, :, None]
    t, c = t.expand(-1, N, -1), c.expand(-1, -1, N)
    out = [torch.ones_like(t, dtype=torch.bool), t == c, t != c, t < c, t > c, (t - c).abs() == 1, t % 2 == 0, t % 2 == 1, t % 2 == c % 2,
           ((OFF % 2) == 0).expand(len(s), N, N)]
    out += [t == k for k in range(V)] + [t >= k for k in range(1, V)] + [t < k for k in range(2, V)]
    return torch.stack(out)


def general(s, windows=None):
    """[n, position] int8 -> [len(STEPS), n, position] int8, in the order of STEPS (windows: a slice of them)."""
    s = s.to(torch.int16)
    mask = MASK if windows is None else MASK[windows]
    m = (relation_masks(s)[None] & mask[:, None, None]).flatten(0, 1)                         # [window*relation, n, position, other]
    t = s[None, :, None, :].expand_as(m)
    own = s[None].expand(len(m), -1, -1)
    some = m.any(3)
    size = m.sum(3, dtype=torch.int16)
    out = []

    def add(value, fallback, ok):
        out.append(torch.where(ok, value, own if fallback == "own" else torch.zeros_like(own)))

    left = m.cumsum(3, dtype=torch.int16)
    right = size[..., None] - left + m
    for rank in (left, right):
        for k in (1, 2, 3):
            value = torch.where(m & (rank == k), t, 0).sum(3, dtype=torch.int16)
            add(value, "own", size >= k)
            add(value, 0, size >= k)
    up = torch.where(m, t, 99).sort(3).values
    down = torch.where(m, t, -1).sort(3, descending=True).values
    for order in (down, up):
        for k in (1, 2, 3):
            add(order[..., k - 1], "own", size >= k)
            add(order[..., k - 1], 0, size >= k)
    middle = up.gather(3, ((size - 1).clamp_min(0) // 2)[..., None].long())[..., 0]
    add(middle, "own", some)
    add(middle, 0, some)
    here, place = P[None, None, :, None].to(torch.int16), P[None, None, None, :].to(torch.int16).expand_as(m)
    out.append(size)
    out.append(torch.where(m, t, 0).sum(3, dtype=torch.int16) % V)
    out.append(torch.where(some, down[..., 0] - up[..., 0], 0))
    tally = torch.stack([(m & (t == v)).sum(3, dtype=torch.int16) for v in range(V)], 3)
    out.append((tally > 0).sum(3, dtype=torch.int16))
    out.append(torch.where(some, (tally * 16 + torch.arange(V - 1, -1, -1, device=D)).argmax(3).to(torch.int16), 0))
    first = torch.where(m, place, 99).amin(3)
    last = torch.where(m, place, -1).amax(3)
    out += [torch.where(some, first, 0), torch.where(some, last, 0), torch.where(some, (first - here[..., 0]).abs(), 0), torch.where(some, (last - here[..., 0]).abs(), 0)]
    for best in (down[..., :1], up[..., :1]):
        out.append(torch.where(some, torch.where(m & (t == best), place, 99).amin(3), 0))
    for best in (down[..., :1], up[..., :1]):
        out.append(torch.where(some, torch.where(m & (t == best), place, -1).amax(3), 0))
    return torch.stack(out, 1).flatten(0, 1).to(torch.int8)


def general_rules(step, a, b):
    """Clauses defining stream b(I,P,V) from stream a(I,P,V); g<b> is a helper."""
    w, r, o, d = step
    lo, hi, own = WINDOWS[w]
    tests = [RELATIONS[r]] + ([f"R>=P+({lo})"] if lo > -7 else []) + ([f"R<=P+({hi})"] if hi < 7 else []) + ([] if own else ["R!=P"])
    g = f"g{b}"
    out = [f"{g}(I,P,R,T) :- {a}(I,P,C), {a}(I,R,T), {', '.join(tests)}."]
    head = f"{b}(I,P,V) :- {a}(I,P,C)"
    empty = [f"{b}(I,P,0) :- {a}(I,P,_), !{g}(I,P,_,_)."]
    kind, k = (o.rsplit(" ", 1) + ["1"])[:2] if o in PICKS and o != "middle" else (o, "1")
    if o in PICKS:
        if kind in ("first", "last"):
            out.append(f"{head}, {g}(I,P,R,V), {int(k) - 1} = count : {{ {g}(I,P,Q,_), Q{'<' if kind == 'first' else '>'}R }}.")
        elif o == "middle":
            out.append(f"{head}, {g}(I,P,_,V), S = count : {{ {g}(I,P,_,_) }}, L = count : {{ {g}(I,P,_,T), T<V }}, E = count : {{ {g}(I,P,_,T), T<=V }}, L<=(S-1)/2, (S-1)/2<E.")
        else:
            sign = ">" if kind == "largest" else "<"
            out.append(f"{head}, {g}(I,P,_,V), L = count : {{ {g}(I,P,_,T), T{sign}V }}, E = count : {{ {g}(I,P,_,T), T{sign}=V }}, L<{k}, {k}<=E.")
        need = 1 if o == "middle" else int(k)
        out.append(f"{b}(I,P,{'C' if d == 'own' else 0}) :- {a}(I,P,{'C' if d == 'own' else '_'}), S = count : {{ {g}(I,P,_,_) }}, S<{need}.")
        return out
    if o == "count":
        return out + [f"{head}, C>=0, V = count : {{ {g}(I,P,_,_) }}."]
    if o == "sum":
        return out + [f"{head}, C>=0, S = sum T : {{ {g}(I,P,_,T) }}, V=S%{V}."]
    if o == "distinct":
        return out + [f"v{g}(I,P,T) :- {g}(I,P,_,T).", f"{head}, C>=0, V = count : {{ v{g}(I,P,_) }}."]
    if o == "commonest":
        return out + [f"n{g}(I,P,T,K) :- {g}(I,P,_,T), K = count : {{ {g}(I,P,_,T) }}.",
                      f"{head}, C>=0, K = max J : {{ n{g}(I,P,_,J) }}, V = min T : {{ n{g}(I,P,T,K) }}."] + empty
    if o == "range":
        return out + [f"{head}, C>=0, A = max T : {{ {g}(I,P,_,T) }}, B = min T : {{ {g}(I,P,_,T) }}, V=A-B."] + empty
    if o.endswith(("first", "last")):
        pick = "min" if o.endswith("first") else "max"
        value = "V=R" if o.startswith("place") else "V=max(R-P,P-R)"
        return out + [f"{head}, C>=0, R = {pick} Q : {{ {g}(I,P,Q,_) }}, {value}."] + empty
    best, pick = "max" if o.endswith("largest") else "min", "max" if o.startswith("last") else "min"
    return out + [f"{head}, C>=0, A = {best} T : {{ {g}(I,P,_,T) }}, V = {pick} R : {{ {g}(I,P,R,A) }}."] + empty


def general_declarations(b):
    g = f"g{b}"
    return [f".decl {b}(i:number, p:number, v:number)", f".decl {g}(i:number, p:number, r:number, t:number)",
            f".decl v{g}(i:number, p:number, t:number)", f".decl n{g}(i:number, p:number, t:number, k:number)"]
