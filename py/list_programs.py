"""Longer edits of a list: two dependent steps, edits at computed places, runs, ranges, joint tests, and repairs. Everything is an expression.

Dependent steps: an edit, then any step on its result that can still see the list before the edit and knows how many elements are left.
Edits at computed places: keep, remove, exchange, move, insert or overwrite, where a place is a number read from the list, even through another place.
Repairs: a test says which places a simple view already explains; any searched stream may explain the others.
"""
import torch

import expressions as ex
import list_edits as le
import rich_steps as rich
from expressions import BEST, CONSTS, D, FIRST, LAST, N, OWN, P, PLACE, READS, RIGHT, SAME, SEEN, SORTED, SUMS, TOPS, V, VARIETY, agg, b2, const, listed
from list_edits import FIXED, at, closed, dropped, last_only

NOT = lambda t: b2("=", t, const(0))
plus = lambda x, k: x if k == 0 else b2("+", x, const(k))
BASE = [FIRST, FIXED[1], LAST, FIXED[2], TOPS[0], TOPS[6], VARIETY[0], SUMS[0], agg("average", "all"), *BEST, FIXED[6]]
PASSED = [agg("count", "all", const(r), "=", b2("%", OWN, const(2))) for r in (0, 1)]
NESTED = [at(plus(x, k)) for x in (FIRST, FIXED[1], LAST, TOPS[0], TOPS[6]) for k in (-1, 0)]
TWICE = [at(plus(at(plus(x, k)), k)) for x in (FIRST, FIXED[1], LAST) for k in (-1, 0)]


def inside(place, last):
    """A place past the end means the end, one before the start means the start."""
    return b2("max", const(0), b2("min", place, last))


def count_of(test):
    return agg("sum", "all", v=NOT(NOT(test)))


def runs(size, value):
    """Element after element, each as a run of size(R) places; value(v, i) gets a reader of the element and the place inside its run."""
    start = agg("sum", "before", v=size)
    begins = ("if", b2("<", const(0), size), start, const(99))
    read = lambda v: agg("last", "all", plus(PLACE, 1), "<", begins, v)
    return ("if", b2("<", PLACE, agg("sum", "all", v=size)), value(read, b2("-", PLACE, read(start))), const(0))


def tests():
    """Tests on one element that may be joined in pairs."""
    against = [FIRST, FIXED[1], LAST, TOPS[0], TOPS[6], agg("average", "all"), READS[0], READS[1]]
    out = [b2(h, OWN, x) for x in against for h in ("=", "<", "<=")] + [b2("=", OWN, const(c)) for c in range(V)] + [b2("<=", OWN, const(c)) for c in range(V - 1)]
    out += [b2("%", OWN, const(2)), b2("%", READS[0], const(2)), b2("%", READS[1], const(2)), b2("%", PLACE, const(2)), *(b2("=", b2("%", OWN, const(k)), const(0)) for k in (3, 4))]
    out += [b2("<", PLACE, const(k)) for k in range(1, N)] + [b2("<", PLACE, x) for x in (FIRST, LAST)] + [SAME[1], SAME[2], b2("=", SAME[0], const(1))]
    return out + [NOT(t) for t in out]


def streams(s, extra=(), memo=None):
    """Yield (streams [k, n, place] int8, naming function). extra: more numbers of the whole list, such as how many elements are left."""
    memo = {} if memo is None else memo
    o = s.int()
    numbers, nt = ex.pool([*extra, *BASE, *PASSED, *NESTED, *TWICE, *CONSTS], s, memo)
    k = len(numbers)
    # one number, or two combined
    yield ex.digits(nt), lambda i: numbers[i]
    for h in ("+", "-", "*", "gap", "mean", "max", "min"):
        yield ex.digits(ex.LEVEL[h](nt[:, None], nt[None]).flatten(0, 1)), lambda c, h=h: b2(h, numbers[c // k], numbers[c % k])
    # a range from one number to another
    for step in (1, 2, 3, -1, -2, -3):
        for i in (0, 1):
            for j in (0, 1):
                v = nt[:, None] + (i + P) * step if step > 0 else nt[:, None] - i + P * step
                ok = v <= nt[None] - j if step > 0 else v >= nt[None] + j
                # the first value, then a fixed difference
                value = lambda c, step=step, i=i: b2("+", plus(numbers[c // k], i * step if step > 0 else -i), b2("*", PLACE, const(step)))
                yield ex.digits(torch.where(ok, v, 0).flatten(0, 1)), lambda c, step=step, j=j, value=value: (
                    "if", b2("<=", value(c), plus(numbers[c % k], -j)) if step > 0 else b2("<=", plus(numbers[c % k], j), value(c)), value(c), const(0))
    # keep, remove, turn round, exchange or move between two computed places, after taking away the first few
    ends, et = ex.pool([*CONSTS[:N + 1], *(plus(x, d) for x in [*extra, *BASE, *PASSED, *NESTED[:6]] for d in (-2, -1, 0, 1, 2, 3)), *(b2("-", const(N), x) for x in [*extra, *BASE[:3]]),
                          *(inside(plus(x, d), extra[0] if extra else const(N)) for x in [*BASE[:6], *extra[1:]] for d in (-1, 0, 1))], s, memo)
    e = len(ends)
    a, b = (z.flatten() for z in torch.meshgrid(torch.arange(e, device=D), torch.arange(e, device=D), indexing="ij"))
    ab = lambda c: (ends[c // e], ends[c % e])
    choose = lambda t, x, y: ("if", t, x, y)
    maps = {
        "keep": (lambda p, l, h: torch.where(p + l < h, p + l, -1), lambda q, l, h: choose(b2("<", b2("+", q, l), h), b2("+", q, l), const(-1))),
        "turn": (lambda p, l, h: torch.where(h - 1 - p >= l, h - 1 - p, -1), lambda q, l, h: choose(b2("<=", l, b2("-", plus(h, -1), q)), b2("-", plus(h, -1), q), const(-1))),
        "remove": (lambda p, l, h: torch.where(p < l, p, p + (h - l).clamp_min(0)), lambda q, l, h: choose(b2("<", q, l), q, b2("+", q, b2("max", b2("-", h, l), const(0))))),
        "exchange": (lambda p, l, h: torch.where(p == l, h, torch.where(p == h, l, p)), lambda q, l, h: choose(b2("=", q, l), h, choose(b2("=", q, h), l, q))),
        "move": (lambda p, l, h: torch.where(p == h, l, p + ((l <= p) & (p < h)).int() - ((h < p) & (p <= l)).int()), lambda q, l, h: choose(
            b2("=", q, h), l, b2("-", b2("+", q, b2("*", b2("<=", l, q), b2("<", q, h))), b2("*", b2("<", h, q), b2("<=", q, l))))),
    }
    for how, (tensor, word) in maps.items():
        for drop in (0, 1, 2) if how != "keep" else (0,):
            for part in range(0, e * e, 20000):
                l, h = et[a[part:part + 20000]][:, :, :1], et[b[part:part + 20000]][:, :, :1]
                w = tensor(P.int() + drop, l, h)
                got = torch.where((w >= 0) & (w < N), o[None].expand(len(w), -1, -1).gather(2, w.clamp(0, N - 1).long()), 0)
                yield ex.digits(got), lambda c, part=part, word=word, drop=drop: at(word(plus(PLACE, drop), *ab(part + c)))
    # write one or two values at a computed place, over none, one or two old ones
    values, vt = ex.pool([*extra, *CONSTS, *BASE, *PASSED, *NESTED[:6]], s, memo)
    for copies in (1, 2):
        for over in (0, 1, 2):
            for drop in (0, 1, 2):
                p = P.int() + drop
                w = torch.where(p < et, p, p - copies + over)
                old_one = torch.where((w >= 0) & (w < N), o[None].expand(e, -1, -1).gather(2, w.clamp(0, N - 1).long()), 0)
                new = (p >= et) & (p < et + copies)
                yield ex.digits(torch.where(new[:, None], vt[None], old_one[:, None]).flatten(0, 1)), lambda c, copies=copies, over=over, drop=drop: written(
                    ends[c // len(values)], values[c % len(values)], copies, over, drop)
    # keep the elements that pass two tests
    ts, tt = ex.pool([NOT(NOT(t)) for t in tests()], s, memo)
    joint = torch.cat([tt[:, None] * tt[None], torch.maximum(tt[:, None], tt[None])]).flatten(0, 1).to(torch.int8)
    kept = ex.fresh(joint)
    joint, kept = joint[kept] != 0, kept.tolist()
    both = lambda i: b2("*" if kept[i] < len(ts) ** 2 else "max", ts[kept[i] % len(ts) ** 2 // len(ts)], ts[kept[i] % len(ts)])
    orders = [PLACE, RIGHT, OWN, b2("-", const(9), OWN), SEEN[8], SEEN[9]]
    report = [OWN, plus(PLACE, 1), at(plus(OWN, -1)), at(OWN)]
    rt = ex.pool_values(report, s, memo)
    for part in range(0, len(joint), 2000):
        t = joint[part:part + 2000]
        room = (P < t.sum(2, keepdim=True))[:, None]
        for q in orders:
            by = ((~t) * 1000 + ex.evaluate(q, s, memo) * 10 + P).argsort(2)
            got = torch.where(room, rt[None].expand(len(t), -1, -1, -1).gather(3, by[:, None].expand(-1, len(rt), -1, -1)), 0)
            yield ex.digits(got.flatten(0, 1)), last_only(lambda c, part=part, q=q: closed(both(part + c // len(report)), q, report[c % len(report)]))
        for kind in ("first", "last", "max", "min", "sum", "product", "average", "distinct", "count"):
            none = int(kind == "product")
            got = ex.aggregate(kind, t[:, :, None, :] & rich.WINDOW_MASK[rich.WHERE["all"]][:1], o[None], torch.full((1, len(s), 1), none, dtype=torch.int32, device=D))
            yield ex.digits(got.expand(-1, -1, N)), last_only(lambda c, part=part, kind=kind, none=none: agg(kind, "all", const(1), "=", both(part + c), OWN, const(none)))
    # each element becomes a run
    sizes = [OWN, plus(OWN, 1), plus(OWN, -1), PLACE, plus(PLACE, 1), RIGHT, plus(RIGHT, 1), READS[0], READS[1], SAME[0], *CONSTS[2:6], *BASE[:3], b2("%", OWN, const(2)), b2("%", OWN, const(3))]
    fields = [OWN, READS[0], READS[1], PLACE]
    st, ft = ex.pool_values(sizes, s, memo).clamp_min(0), ex.pool_values(fields, s, memo)
    shapes = [(lambda v, i, f=f: f(v, i)) for f in (
        lambda v, i: v(OWN), lambda v, i: i, lambda v, i: plus(i, 1), lambda v, i: b2("-", v(OWN), i), lambda v, i: b2("-", plus(v(OWN), -1), i), lambda v, i: b2("+", v(OWN), i), lambda v, i: v(READS[0]),
        lambda v, i: v(READS[1]), lambda v, i: v(PLACE), lambda v, i: plus(v(PLACE), 1), lambda v, i: ("if", i, const(0), v(OWN)), lambda v, i: b2("*", v(OWN), plus(i, 1)))]
    simple = torch.cat([torch.ones_like(tt[:1]), tt]) != 0
    named = lambda i: const(1) if i == 0 else ts[i - 1]
    for other in (1, 0):
        size = torch.where(simple[:, None], st[None], other).flatten(0, 1)
        start = size.cumsum(2) - size
        begins = torch.where(size > 0, start, 99)
        source = N - 1 - (begins[:, :, None, :] <= P[:, None]).flip(3).to(torch.int8).argmax(3)
        i = P - start.gather(2, source)
        room = P < size.sum(2, keepdim=True)
        own, before, after, place = ft[None].expand(len(size), -1, -1, -1).gather(3, source[:, None].expand(-1, len(fields), -1, -1)).unbind(1)
        got = torch.stack([own, i, i + 1, own - i, own - 1 - i, own + i, before, after, place, place + 1, torch.where(i != 0, 0, own), own * (i + 1)], 1)
        single = simple[:, None].expand(-1, len(sizes), -1, -1).flatten(0, 1).gather(2, source)                                      # elements that fail the test stay as they are
        yield ex.digits(torch.where(room[:, None], torch.where(single[:, None], got, own[:, None]), 0).flatten(0, 1)), last_only(lambda c, other=other: run_name(
            named(c // len(shapes) // len(sizes)), sizes[c // len(shapes) % len(sizes)], other, shapes[c % len(shapes)]))


def run_name(test, size, other, shape):
    size = b2("max", size, const(0))
    if test == const(1):
        return runs(size, shape)
    return runs(("if", test, size, const(other)), lambda v, i: ("if", v(test), shape(v, i), v(OWN)))


def written(end, value, copies, over, drop):
    here = plus(PLACE, drop)
    old_place = ("if", b2("<", here, end), here, plus(here, over - copies))
    return ("if", b2("*", b2("<=", end, here), b2("<", here, plus(end, copies))), value, at(old_place))


EVEN, SEEN_BEFORE = NOT(b2("%", OWN, const(2))), SAME[1]
OTHER_THAN_FIRST = NOT(b2("=", OWN, FIRST))
KEPT = [(t, q) for t, q in [(NOT(SEEN_BEFORE), PLACE), (NOT(SEEN_BEFORE), OWN), (NOT(SEEN_BEFORE), b2("-", const(9), OWN)), (NOT(SAME[2]), PLACE), (SEEN_BEFORE, PLACE), (b2("=", SAME[0], const(1)), PLACE), (EVEN, PLACE), (NOT(EVEN), PLACE),
        (b2("<", FIRST, OWN), PLACE), (b2("<", OWN, FIRST), PLACE), (b2("=", OWN, FIRST), PLACE), (OTHER_THAN_FIRST, PLACE), (OWN, PLACE), (NOT(b2("=", OWN, TOPS[0])), PLACE), (NOT(b2("=", OWN, TOPS[6])), PLACE),
        (NOT(b2("=", OWN, READS[0])), PLACE), (b2("%", PLACE, const(2)), PLACE), (NOT(b2("%", PLACE, const(2))), PLACE)]]
WOVEN = [("if", b2("%", PLACE, const(2)), at(b2("/", PLACE, const(2)), const(0)) if x is None else ("then", x, at(b2("/", PLACE, const(2)))), at(b2("/", PLACE, const(2)))) for x in (None, READS[4], SORTED[0], SORTED[1])]
# first steps: (expression, how many elements it leaves or None for all eight)
EDITS = [(closed(t, q, OWN), count_of(t)) for t, q in KEPT] + [(dropped(OWN, k), const(N - k)) for k in (1, 2)] + [(("if", b2("<", PLACE, const(N - 1)), OWN, const(0)), const(N - 1))]
EDITS += [(e, None) for e in [*WOVEN, agg("sum", "up to here"), b2("*", OWN, const(2)), b2("-", OWN, FIRST), b2("*", OWN, FIRST), b2("*", OWN, plus(PLACE, 1)), plus(OWN, 1)]]


class Repairs:
    """Targets y [n, place] on inputs s. A test and a simple view explain most places; feed() looks for a stream that explains the rest."""

    def __init__(self, s, y, most=400):
        memo = {}
        core, ct = ex.pool([OWN, PLACE, *READS, *TOPS[:4], *TOPS[6:10], *SAME, *BEST, *CONSTS, VARIETY[0]], s, memo)
        t, said = ex.comparisons(core, ct, s, memo)
        single, st = ex.pool([NOT(NOT(x)) for x in tests()], s, memo)
        a, b = torch.triu_indices(len(single), len(single), 1, device=D)
        t = torch.cat([t != 0, torch.maximum(st[a], st[b]) != 0]).flatten(1)
        a, b = a.tolist(), b.tolist()
        count = len(t) - len(a)
        name = lambda i: said(i) if i < count else b2("max", single[a[i - count]], single[b[i - count]])
        views, vt = ex.pool([OWN, *READS[:5], *SORTED, *(listed("offset", k) for k in (-2, 2)), const(0)], s, memo)
        self.y, self.rest, self.names = y.flatten(), [], []
        for view, v in zip(views, vt):
            wrong = (ex.digits(v) != y).flatten()
            if not wrong.any():
                continue
            for side, mask in ((0, t), (1, ~t)):                            # side 0: the stream answers where the test holds
                size = mask.sum(1)
                ok = (~(wrong & ~mask).any(1) & (size < .8 * wrong.numel())).nonzero()[:, 0]
                self.rest += [(int(size[i]), len(self.names) + n, mask[i]) for n, i in enumerate(ok[size[ok].argsort(stable=True)][:most].tolist())]
                self.names += [(name(i), view, side) for i in ok[size[ok].argsort(stable=True)][:most].tolist()]
        self.rest.sort(key=lambda z: z[:2])
        self.names = [self.names[n] for _, n, _ in self.rest[:most]]
        self.masks = torch.stack([m for _, _, m in self.rest[:most]]).float() if self.rest else None
        self.found = {}

    def feed(self, t, name):
        if self.masks is None:
            return
        for b in range(0, len(t), 100000):
            wrong = (t[b:b + 100000].flatten(1) != self.y).float() @ self.masks.T
            for i, j in (wrong == 0).nonzero()[:400].tolist():
                if len(self.found.setdefault(j, [])) < 6:
                    self.found[j].append((name, b + i))

    def joined(self, check, limit=4):
        x, y = check
        size, wrong = (lambda e: len(ex.rules(e, "a", "b"))), {}
        for j in sorted(self.found)[:60]:
            test, view, side = self.names[j]
            for f, i in self.found[j]:
                e = le.as_expression(f(i))
                e = ("if", test, e, view) if side == 0 else ("if", test, view, e)
                if e not in wrong:
                    wrong[e] = int((ex.apply(e, x) != y).any(1).sum())
        return sorted(wrong, key=lambda e: (wrong[e], size(e)))[:limit]
