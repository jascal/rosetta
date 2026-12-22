"""Edits of a whole list, and an assembler that explains different places or different cases by different streams. Everything is an expression.

Editing steps: keep the elements that pass a test, close the gaps, and report their values, places or counts; summarise them; read at a computed
place; choose between two views of the list by place or by a test on the whole list.
Assembler: feed() it every stream that is searched. It remembers which places of the target a stream gets right on all sequences, and which whole
sequences it gets right, then joins at most four streams by place, or two by a test.
"""
from itertools import combinations

import torch

import compose_program as old
import expressions as ex
import rich_steps as rich
from expressions import CONSTS, D, FIRST, LAST, N, OWN, P, PLACE, READS, RIGHT, SAME, SORTED, SUMS, TOPS, V, VARIETY, agg, b2, const, listed

FIXED = [listed("fixed", k) for k in range(N)]
OFFSETS = [listed("offset", k) for k in (-4, -3, -2, -1, 1, 2, 3, 4)]
SINGLE = [*FIXED, TOPS[0], TOPS[6], SUMS[0], VARIETY[0], agg("average", "all"), *ex.BEST]            # one number for the whole list
at = lambda place, default=const(0): agg("first", "all", place, "=", PLACE, OWN, default)
swap = lambda i, j: ("step", "derived", ("permute", tuple(j if p == i else i if p == j else p for p in range(N))))


def pick_tests():
    """Tests on a place, the same for all lists or set by one number of the list."""
    marks = CONSTS[:N] + [b2("+", x, const(k)) for x in SINGLE for k in (-1, 0, 1)] + [b2("%", x, const(N)) for x in SINGLE]
    return [b2(h, PLACE, m) for m in marks for h in ("=", "<")] + [b2("%", PLACE, const(2)), b2("%", b2("/", PLACE, const(2)), const(2))]


def list_tests():
    """Tests on the whole list."""
    pairs = [b2(h, FIXED[i], FIXED[j]) for i in range(N) for j in range(N) if i != j for h in ("=", "<") if h == "<" or i < j]
    levels = [b2("<=", const(t), x) for x in SINGLE for t in range(1, V)] + [b2("=", const(t), x) for x in FIXED for t in range(V)]
    levels += [b2("<=", const(t), SUMS[0]) for t in range(10, 60)] + [b2("%", x, const(2)) for x in SINGLE]
    counts = [b2("<=", const(k), agg("count", "all", const(c), r, OWN)) for c in range(V) for r in ("=", "<") for k in (1, 2, 3, 4)]
    lower = agg("sum", "all", PLACE, "any", PLACE, b2("*", OWN, b2("<", PLACE, const(4))))
    upper = b2("-", SUMS[0], lower)
    halves = [b2(h, x, y) for x, y in ((lower, upper), (upper, lower)) for h in ("<", "=")]
    halves += [b2("<=", const(k), agg("max", "all", v=SAME[0])) for k in (2, 3, 4, 5)] + [b2("<=", const(k), VARIETY[0]) for k in range(2, N + 1)]
    return pairs + levels + counts + halves + [b2("<", x, y) for x in SINGLE[8:] for y in SINGLE if x != y] + [b2("=", x, y) for x in SINGLE[8:] for y in SINGLE if x != y]


def views():
    """The list as it is, moved, sorted, with one element taken out or two exchanged."""
    out = [OWN, READS[4], *SORTED, *OFFSETS, *(listed("rotate", k) for k in range(1, N))]
    out += [at(b2("+", PLACE, b2("<=", const(k), PLACE))) for k in range(1, N - 1)]
    out += [swap(i, j) for i, j in combinations(range(N), 2)]
    out += [("if", b2("<", PLACE, const(k)), OWN, const(0)) for k in range(1, N)]
    return out + [const(0), *TOPS[4:6], *TOPS[10:12], *SINGLE[:N], TOPS[0], TOPS[6]]


ARMS = [OWN, READS[4], *SORTED, *OFFSETS, *CONSTS, *SINGLE, b2("-", FIRST, const(1)), b2("+", FIRST, const(1)), b2("-", LAST, const(1)), b2("+", LAST, const(1)), PLACE, b2("+", PLACE, const(1))]


def last_only(name):
    """Mark streams that are searched as a last step only: there are too many to follow each with every listed step."""
    name.last_only = True
    return name


def all_streams(s):
    """Yield (streams [k, n, place] int8, naming function)."""
    memo = {}
    core, ct = ex.pool([*ex.CORE, *(q for q in FIXED if q not in ex.CORE), *(b2("%", OWN, const(k)) for k in (3, 4, 5)), *(b2("%", OWN, b2("max", x, const(1))) for x in (FIRST, LAST, TOPS[0])), *(b2("%", b2("+", OWN, READS[i]), const(2)) for i in (0, 1))], s, memo)
    tests, said = ex.comparisons(core, ct, s, memo)
    kept = ex.fresh(torch.cat([tests, 1 - tests]))                          # "not equal" is missing from the comparisons
    tests, kept, base = torch.cat([tests, 1 - tests])[kept] != 0, kept.tolist(), len(tests)
    name = lambda i: said(kept[i]) if kept[i] < base else b2("=", said(kept[i] - base), const(0))
    # keep, close up, report
    report = [OWN, PLACE, b2("+", PLACE, const(1)), READS[0], READS[1], READS[4], SAME[0], b2("-", const(9), OWN), b2("+", OWN, OWN), b2("+", OWN, FIRST), b2("-", OWN, FIRST), b2("+", OWN, const(1)),
              b2("*", OWN, OWN), b2("+", OWN, PLACE), *(b2("/", OWN, const(k)) for k in (2, 3))]
    rt = ex.pool_values(report, s, memo)
    orders = [PLACE, RIGHT, OWN, b2("-", const(9), OWN), SAME[0], b2("-", const(9), SAME[0])]
    for part in range(0, len(tests), 2000):
        t = tests[part:part + 2000]
        room = (P < t.sum(2, keepdim=True))[:, None]
        for q in orders:
            by = ((~t) * 1000 + ex.evaluate(q, s, memo) * 10 + P).argsort(2)
            got = rt[None].expand(len(t), -1, -1, -1).gather(3, by[:, None].expand(-1, len(rt), -1, -1))
            if q in orders[:4]:                                             # the others stay, behind
                yield ex.digits(got[:, 0]), lambda c, part=part, q=q: agg("first", "all", PLACE, "=", ex.rank(closing(name(part + c), q)))
            yield ex.digits(torch.where(room[:, 0], got[:, 0], 0)), lambda c, part=part, q=q: closed(name(part + c), q, OWN)
            yield ex.digits(torch.where(room, got, 0)[:, 1:].flatten(0, 1)), last_only(lambda c, part=part, q=q: closed(name(part + c // (len(rt) - 1)), q, report[c % (len(rt) - 1) + 1]))
        # summaries of the elements that pass
        for w in ("all", "before", "after", "up to here", "from here"):
            m = t[:, :, None, :] & rich.WINDOW_MASK[rich.WHERE[w]]
            for kind in ("first", "last", "max", "min", "sum", "product", "average", "distinct", "count"):
                if kind != "product" and w != "all" and kind != "sum":
                    continue
                none = int(kind == "product")
                yield ex.digits(ex.aggregate(kind, m, s.int()[None], torch.full_like(s, none, dtype=torch.int32)[None]).expand(-1, -1, N)), lambda c, part=part, w=w, kind=kind, none=none: agg(
                    kind, w, const(1), "=", name(part + c), OWN, const(none))
    # each element becomes none, one or two
    extra = [OWN, *CONSTS, SAME[0], b2("+", OWN, const(1)), b2("-", OWN, const(1)), b2("%", OWN, const(2)), b2("/", OWN, const(2)), b2("/", b2("+", OWN, const(1)), const(2)), PLACE, b2("+", PLACE, const(1)), FIRST,
             LAST, READS[0], READS[1], b2("*", OWN, const(2)), b2("-", const(9), OWN), b2("%", b2("+", OWN, const(1)), const(2))]
    et = ex.pool_values(extra, s, memo)
    o, many_extra = s.int()[None], len(extra)
    simple = torch.cat([tests, torch.ones_like(tests[:1])])
    named = lambda i: name(i) if i < len(tests) else const(1)
    for part in range(0, len(simple), 1000):
        t = simple[part:part + 1000]
        for other in (1, 0):
            size = torch.where(t, 2, other)
            start = size.cumsum(2) - size
            begins = torch.where(size > 0, start, 99)
            source = N - 1 - (begins[:, :, None, :] <= P[:, None]).flip(3).to(torch.int8).argmax(3)
            shift = P - start.gather(2, source)
            room = P < size.sum(2, keepdim=True)
            own = o.expand(len(t), -1, -1).gather(2, source)
            chosen = et[None].expand(len(t), -1, -1, -1).gather(3, source[:, None].expand(-1, many_extra, -1, -1))
            double = t.gather(2, source)
            for early in (False, True):
                lead, tail = (chosen, own[:, None]) if early else (own[:, None], chosen)
                got = torch.where(double[:, None], torch.where(shift[:, None] == 0, lead, tail), own[:, None])
                yield ex.digits(torch.where(room[:, None], got, 0).flatten(0, 1)), last_only(lambda c, part=part, other=other, early=early: expanded(
                    named(part + c // many_extra), other, *((extra[c % many_extra], OWN) if early else (OWN, extra[c % many_extra]))))
            half = torch.where(double, torch.where(shift == 0, own // 2, own - own // 2), own)
            yield ex.digits(torch.where(room, half, 0)), lambda c, part=part, other=other: expanded(named(part + c), other, b2("/", OWN, const(2)), b2("-", OWN, b2("/", OWN, const(2))))
    # slices with computed ends: kept or taken out, turned round, or moved
    ends = [*CONSTS[:N + 1], *SINGLE, *(b2("+", x, const(k)) for x in SINGLE for k in (-1, 1)), agg("count", "all", const(1), "=", b2("%", OWN, const(2))),
            agg("count", "all", const(0), "=", b2("%", OWN, const(2)))]
    ends += [b2("-", const(N), x) for x in ends[N + 1:]]
    ends, en = ex.pool(ends, s, memo)
    a, b = torch.meshgrid(torch.arange(len(ends), device=D), torch.arange(len(ends), device=D), indexing="ij")
    a, b = a.flatten(), b.flatten()
    low, high = en[a], en[b]
    inside = (P >= low) & (P < high)
    slot = lambda c: (ends[c // len(ends)], ends[c % len(ends)])
    within = lambda c: b2("*", b2("<=", slot(c)[0], PLACE), b2("<", PLACE, slot(c)[1]))
    for t, word in ((inside, within), (~inside, lambda c: b2("=", within(c), const(0)))):
        for q in (PLACE, RIGHT):
            by = ((~t) * 1000 + ex.evaluate(q, s, memo) * 10 + P).argsort(2)
            got = o.expand(len(t), -1, -1).gather(2, by)
            yield ex.digits(torch.where(P < t.sum(2, keepdim=True), got, 0)), lambda c, q=q, word=word: closed(word(c), q, OWN)
            yield ex.digits(got), lambda c, q=q, word=word: agg("first", "all", PLACE, "=", ex.rank(closing(word(c), q)))
    turned = torch.where(inside, low + high - 1 - P, P)
    for drop in (0, 1, 2):                                                  # after taking away the first few
        where = turned[:, :, (P + drop).clamp_max(N - 1)]
        got = torch.where((where >= 0) & (where < N) & (P + drop < N), o.expand(len(where), -1, -1).gather(2, where.clamp(0, N - 1).long()), 0)
        yield ex.digits(got), lambda c, drop=drop: dropped(at(("if", within(c), b2("-", b2("+", *slot(c)), b2("+", PLACE, const(1))), PLACE)), drop)
        if drop:
            length = N - drop
            where = torch.fmod(P + en, length) + drop
            got = torch.where((P < length) & (P + en >= 0), o.expand(len(en), -1, -1).gather(2, where.clamp(0, N - 1).long()), 0)
            yield ex.digits(got), lambda c, drop=drop, length=length: ("if", b2("*", b2("<", PLACE, const(length)), b2("<=", const(0), b2("+", PLACE, ends[c]))), at(b2("+", b2("%", b2("+", PLACE, ends[c]), const(length)), const(drop))), const(0))
    # read at a computed place
    here = [b2(h, PLACE, x) for x in SINGLE for h in "+-"] + [b2("-", x, PLACE) for x in SINGLE] + SINGLE + [b2("*", PLACE, const(k)) for k in (2, 3)] + [b2("/", PLACE, const(k)) for k in (2, 3, 4)]
    here += [b2("%", PLACE, x) for x in CONSTS[2:7]] + [OWN, b2("-", const(N), OWN), b2("+", PLACE, OWN), b2("-", PLACE, OWN)]
    reads = [at(b2("+", x, const(k)), d) for x in here for k in (-2, -1, 0, 1, 2) for d in (const(0), OWN)]
    reads += [at(b2("%", b2("+", x, const(8 * N + k)), const(N))) for x in here for k in (-1, 0, 1)]
    yield ex.digits(ex.pool_values(reads, s, memo)), lambda i: reads[i]
    # two views joined by a test on the place, or on the list
    for ts, vs in ((pick_tests(), ARMS), (list_tests(), views())):
        ts, tt = ex.pool([b2("=", b2("=", x, const(0)), const(0)) for x in ts], s, memo)
        vs, vt = ex.pool(vs, s, memo)
        for i in range(0, len(ts), 40):
            t = torch.where(tt[i:i + 40, None, None] != 0, vt[None, :, None], vt[None, None])
            yield ex.digits(t.flatten(0, 2)), last_only(lambda c, i=i, ts=ts, vs=vs: ("if", ts[i + c // len(vs) ** 2], vs[c // len(vs) % len(vs)], vs[c % len(vs)]))
    # one number for the whole list, combined from two
    single, st = ex.pool([*SINGLE, *(agg("count", "all", const(c), r, OWN) for c in range(V) for r in ("=", "<"))], s, memo)
    for h in ("+", "-", "*", "gap", "mean", "max", "min"):
        yield ex.digits(ex.LEVEL[h](st[:, None], st[None]).flatten(0, 1)), lambda c, h=h: b2(h, single[c // len(single)], single[c % len(single)])


def dropped(e, k):
    """e with its first k places taken away."""
    return e if k == 0 else agg("first", "all", b2("+", PLACE, const(k)), "=", PLACE, e)


def expanded(test, other, first, second):
    """Elements that pass become two, the others one (themselves) or none."""
    size = ("if", test, const(2), const(other))
    start = agg("sum", "before", v=size)
    begins = ("if", size, start, const(99))
    read = lambda v: agg("last", "all", b2("+", PLACE, const(1)), "<", begins, v)
    twice = ("if", b2("=", read(start), PLACE), read(("if", test, first, OWN)), read(second))
    return ("if", b2("<", PLACE, agg("sum", "all", v=size)), twice, const(0))


def closing(test, order):
    """A key that puts the elements that pass first."""
    return b2("+", b2("*", b2("=", test, const(0)), const(1000)), b2("+", b2("*", order, const(10)), PLACE))


def closed(test, order, report):
    """The report on the elements that pass, in the given order, moved together to the front; 0 behind them."""
    key = closing(test, order)
    return ("if", b2("<", PLACE, agg("sum", "all", v=b2("=", b2("=", test, const(0)), const(0)))), agg("first", "all", PLACE, "=", ex.rank(key), report), const(0))


EVEN = b2("=", b2("%", OWN, const(2)), const(0))
FIRST_EDITS = [at(b2("+", PLACE, const(1))), at(b2("+", PLACE, const(2))), ("if", b2("<", PLACE, const(N - 1)), OWN, const(0)),
               closed(EVEN, PLACE, OWN), closed(b2("%", OWN, const(2)), PLACE, OWN), closed(b2("=", SAME[1], const(0)), PLACE, OWN), closed(b2("=", SAME[1], const(0)), OWN, OWN),
               closed(b2("<", FIRST, OWN), PLACE, OWN), closed(b2("<", OWN, FIRST), PLACE, OWN), closed(b2("=", OWN, FIRST), PLACE, OWN), closed(b2("=", b2("=", OWN, FIRST), const(0)), PLACE, OWN),
               closed(b2("=", b2("=", OWN, const(0)), const(0)), PLACE, OWN), agg("sum", "up to here"), b2("*", OWN, const(2)), b2("-", OWN, FIRST)]      # first steps besides the listed ones


def as_expression(link):
    return link[1] if link[0] == "expression" else ("step", "listed" if link[0] == "step" else link[0], link[1])


class Assembler:
    """Targets y [m, n, place] on inputs s [n, place]; each stream is compared with every target."""

    def __init__(self, s, y, cases=True):
        g = torch.Generator(D).manual_seed(11)
        self.r = torch.randint(-2 ** 62, 2 ** 62, (len(s),), generator=g, device=D)
        self.y, self.want = y, (y * self.r[:, None]).sum(1)
        self.places = [{} for _ in y]                                       # bit pattern of right places -> up to three names
        self.tests = None
        if cases and 20 <= len(s) <= 62:
            self.names, t = ex.pool([b2("=", b2("=", x, const(0)), const(0)) for x in list_tests()], s, {})
            self.bit = 2 ** torch.arange(len(s), device=D)
            t = ((t[:, :, 0] != 0) * self.bit).sum(1)
            both = torch.stack([t, self.bit.sum() - t], 1)
            size = sum(((both[:, 0] >> i) & 1) for i in range(len(s)))
            ok = (size >= 5) & (size <= len(s) - 5)
            self.names, self.tests = [self.names[i] for i in ok.nonzero()[:, 0].tolist()], both[ok]
            self.sides = [{} for _ in y]

    def feed(self, t, name, weights=2 ** torch.arange(N, device=D)):
        for b in range(0, len(t), 100000):
            u = t[b:b + 100000]
            h = torch.cat([(v * self.r[:, None]).sum(1) for v in u.split(30000)])
            for m, want in enumerate(self.want):
                code = ((h == want) * weights).sum(1)
                hit = code.nonzero()[:, 0]
                if len(hit):
                    found, c = self.places[m], code[hit]
                    for v in c.unique().tolist():
                        if len(found.setdefault(v, [])) < 6:
                            found[v] += [(name, b + i) for i in hit[c == v][:2].tolist()]
            if self.tests is not None:
                for m, y in enumerate(self.y):
                    rows = torch.cat([((v == y).all(2) * self.bit).sum(1) for v in u.split(20000)])
                    some = (rows & (rows - 1)).nonzero()[:, 0]
                    if not len(some):
                        continue
                    kept, where = rows[some].unique(return_inverse=True)
                    first = torch.full((len(kept),), len(some), device=D).scatter_reduce_(0, where, torch.arange(len(some), device=D), "amin")
                    good = (kept[:, None, None] & self.tests) == self.tests                             # stream, test, side
                    for j, side in good.any(0).nonzero().tolist():
                        got = self.sides[m].setdefault((j, side), [])
                        if len(got) < 12:
                            got.append((name, b + int(some[first[good[:, j, side].to(torch.int8).argmax()]])))

    def joined(self, m=0, limit=12, check=None, pieces=8):
        """Candidate expressions for target m, simplest first; with check = (inputs, targets), best on those first, which settles ties."""
        out, found = [], self.places[m]
        named = lambda f: as_expression(f[0](f[1]))
        if check is not None:                                               # pieces that were right by chance lose their places here
            again, order = {}, sorted(found, key=lambda c: -bin(c).count("1"))
            for e in [*CONSTS, *[named(f) for c in dict.fromkeys(c for p in range(N) for c in [c for c in order if c >> p & 1][:pieces]) for f in found[c][:6]]]:
                right = (ex.apply(e, check[0]) == check[1]).float().mean(0) > .99
                c = sum(2 ** p for p in right.nonzero()[:, 0].tolist())
                if c and e not in again.setdefault(c, []):
                    again[c].append(e)
            found, named = {c: sorted(z, key=lambda e: len(ex.rules(e, "a", "b")))[:3] for c, z in again.items()}, lambda e: e
        codes = [c for c in found if not any(c != d and c & d == c for d in found)]
        for k in range(2, 5):
            for combo in combinations(codes, k):
                if sum((2 ** p) for p in range(N) if any(c >> p & 1 for c in combo)) == 2 ** N - 1:
                    for turn in range(3):
                        out.append(("pick", tuple(next(i for i, c in enumerate(combo) if c >> p & 1) for p in range(N)), tuple(named(found[c][min(turn, len(found[c]) - 1)]) for c in combo)))
            if out:
                break
        if self.tests is not None:
            memo = {}

            def right(f):
                e = as_expression(f[0](f[1]))
                if e not in memo:
                    memo[e] = (ex.apply(e, check[0]) == check[1]).all(1)
                return e, memo[e]

            for j, side in list(self.sides[m]):
                if side == 0 and (j, 1) in self.sides[m] and len(out) < 400:
                    arms = [[as_expression(f[0](f[1])) for f in self.sides[m][j, k][:1]] for k in (0, 1)]
                    if check is not None:                                   # the best of each side on the lists where it applies
                        true = ex.evaluate(self.names[j], check[0])[:, 0] != 0
                        arms = [[max((right(f) for f in self.sides[m][j, k]), key=lambda z: int(z[1][true if k == 0 else ~true].sum()))[0]] for k in (0, 1)]
                    out.append(("if", self.names[j], arms[0][0], arms[1][0]))
        size = lambda e: len(ex.rules(e, "a", "b"))
        if check is not None:
            s, y = check
            wrong = {e: int((ex.apply(e, s) != y).any(1).sum()) for e in out[:400]}
            return sorted(wrong, key=lambda e: (wrong[e], size(e)))[:limit]
        return sorted(out[:400], key=size)[:limit]
