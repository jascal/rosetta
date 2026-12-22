"""Sixty kinds of sequence operation (8 positions, values 0..9) for validating program recovery. numpy only.

KINDS: name -> one-sentence description.  draw(name, rng) -> (name, *parameters).  apply(op, s, x) -> [sequences, 8].
"Up to here" includes the position itself. No kind uses x; it is accepted for a uniform interface.
"""
import numpy as np

N, V = 8, 10
P = np.arange(N)
OTHER, OWN = P[None, :], P[:, None]
KINDS, DRAW, RUN = {}, {}, {}


def kind(name, text, **options):
    """Register an operation; each option lists the values its parameter may take."""
    def add(f):
        name_ = "practice " + name
        KINDS[name_], DRAW[name_], RUN[name_] = text, list(options.values()), f
        return f
    return add


def draw(name, rng):
    return (name,) + tuple(o[int(rng.integers(len(o)))] for o in DRAW[name])


def apply(op, s, x):
    s = np.array(s, dtype=np.int64)                                         # a copy: the caller's array is never touched
    return np.asarray(RUN[op[0]](s, *op[1:])).astype(np.int64)


def spread(column):
    return np.repeat(column[:, None], N, 1)


def pack(s, keep, pad=0):
    """Kept values closed up to the left, the rest filled with pad."""
    order = np.argsort(~keep, 1, kind="stable")
    return np.where(np.take_along_axis(keep, order, 1), np.take_along_axis(s, order, 1), pad)


def equal(s):
    return s[:, None, :] == s[:, :, None]                                   # [sequence, position, other position]


def tally(s):
    return (s[:, :, None] == np.arange(V)).sum(1)                           # [sequence, value]


def last(hit, s, default):
    """Value at the last position where hit[sequence, position, other position], else default."""
    q = N - 1 - hit[:, :, ::-1].argmax(2)
    return np.where(hit.any(2), np.take_along_axis(s, q, 1), default)


def first(hit, s, default):
    return np.where(hit.any(2), np.take_along_axis(s, hit.argmax(2), 1), default)


def flipped(f, s, side):
    """Run a left-to-right operation from the left or from the right."""
    return f(s) if side == "left" else f(s[:, ::-1])[:, ::-1]


SIDES = ["left", "right"]
ENDS = ["max", "min"]


@kind("running sum", "Sum modulo 10 of all values from one end of the sequence up to here.", side=SIDES)
def f(s, side):
    return flipped(lambda t: t.cumsum(1) % 10, s, side)


@kind("distinct so far", "How many different values occur from one end of the sequence up to here.", side=SIDES)
def f(s, side):
    return flipped(lambda t: (~(equal(t) & (OTHER < OWN)).any(2)).cumsum(1), s, side)


@kind("distance to same value", "How many positions back (or ahead) the same value last (next) occurs, 0 if it does not.", way=["back", "ahead"])
def f(s, way):
    def back(t):
        hit = equal(t) & (OTHER < OWN)
        return np.where(hit.any(2), P - (hit * P).max(2), 0)
    return flipped(back, s, "left" if way == "back" else "right")


@kind("closest different value", "The closest earlier (or later) value that differs from the own value, the own value if there is none.", way=["earlier", "later"])
def f(s, way):
    return last(~equal(s) & (OTHER < OWN), s, s) if way == "earlier" else first(~equal(s) & (OTHER > OWN), s, s)


def starts(s):
    return np.concatenate([np.ones((len(s), 1), bool), s[:, 1:] != s[:, :-1]], 1)


@kind("run length", "Length of the block of equal adjacent values that the position belongs to.")
def f(s):
    run = starts(s).cumsum(1)
    return equal(run).sum(2)


@kind("delete small values", "Delete all values below c, close the gaps to the left and fill up with 0.", c=[2, 3, 4, 5, 6])
def f(s, c):
    return pack(s, s >= c)


@kind("keep first occurrences", "Delete every value that occurred before, close the gaps to the left and fill up with 0.")
def f(s):
    return pack(s, ~(equal(s) & (OTHER < OWN)).any(2))


@kind("most common value", "Every position gets the most common value of the sequence, ties going to the smallest (or largest) value.", tie=["smallest", "largest"])
def f(s, tie):
    n = tally(s)
    return spread(n.argmax(1) if tie == "smallest" else V - 1 - n[:, ::-1].argmax(1))


@kind("median of three", "The median of the value and its two neighbours; the two end positions stay unchanged.")
def f(s):
    out = s.copy()
    out[:, 1:-1] = np.sort(np.stack([s[:, :-2], s[:, 1:-1], s[:, 2:]]), 0)[1]
    return out


@kind("fill from the left", "Replace each value below c by the last earlier value that is at least c, if there is one.", c=[3, 4, 5, 6])
def f(s, c):
    return last((s >= c)[:, None, :] & (OTHER <= OWN), s, s)


@kind("local average", "Average, rounded down, of the values at most r positions away.", r=[1, 2])
def f(s, r):
    near = (np.abs(OTHER - OWN) <= r).astype(int)
    return s @ near // near.sum(0)


@kind("keep peaks", "Keep a value that no direct neighbour exceeds, and replace every other value by 0.")
def f(s):
    e = np.pad(s, ((0, 0), (1, 1)), constant_values=-1)
    return np.where((s >= e[:, :-2]) & (s >= e[:, 2:]), s, 0)


@kind("sort adjacent pairs", "Cut the sequence into adjacent pairs, starting at position 0 or 1, and put each pair in ascending order.", start=[0, 1])
def f(s, start):
    out = s.copy()
    for i in range(start, N - 1, 2):
        out[:, i], out[:, i + 1] = np.minimum(s[:, i], s[:, i + 1]), np.maximum(s[:, i], s[:, i + 1])
    return out


@kind("reverse one part", "Reverse the first (or last) k values and leave the others in place.", side=SIDES, k=[3, 4, 5, 6, 7])
def f(s, side, k):
    return flipped(lambda t: np.concatenate([t[:, :k][:, ::-1], t[:, k:]], 1), s, side)


@kind("rotate by a value", "Rotate the sequence to the left by as many positions as its first (or last) value says.", source=["first", "last"])
def f(s, source):
    return np.take_along_axis(s, (P + s[:, [0 if source == "first" else N - 1]]) % N, 1)


@kind("follow pointer", "Read the value at the position that the own value names, counting positions modulo 8.")
def f(s):
    return np.take_along_axis(s, s % N, 1)


@kind("jump by own value", "Read the value as many positions to the left (or right) as the own value says, the own value if that is outside.", way=SIDES)
def f(s, way):
    q = P - s if way == "left" else P + s
    return np.take_along_axis(s, np.where((q >= 0) & (q < N), q, P), 1)


@kind("reverse up to marker", "Reverse the part from the start through the first value that is at least c; unchanged if there is none.", c=[6, 7, 8, 9])
def f(s, c):
    hit = s >= c
    end = np.where(hit.any(1), hit.argmax(1), 0)[:, None]
    return np.take_along_axis(s, np.where(P <= end, end - P, P), 1)


@kind("what followed last time", "The value that came right after the most recent earlier occurrence of the own value, or 0 if it is new.")
def f(s):
    return last(equal(s) & (OTHER < OWN), np.roll(s, -1, 1), 0)


@kind("beside the extreme", "Every position gets the value just left (or right) of the first maximum (or minimum), wrapping around the ends.", end=ENDS, way=SIDES)
def f(s, end, way):
    q = s.argmax(1) if end == "max" else s.argmin(1)
    return spread(s[np.arange(len(s)), (q + (1 if way == "right" else -1)) % N])


@kind("dense rank", "How many different values in the sequence are smaller than the own value.")
def f(s):
    seen = tally(s) > 0
    return np.take_along_axis(seen.cumsum(1) - seen, s, 1)


@kind("where the sorted values were", "Position i gets the original position of the i-th smallest value, equal values from left to right.")
def f(s):
    return np.argsort(s, 1, kind="stable")


@kind("multiply the number", "Read the sequence as an 8-digit decimal number and multiply it by k, dropping the overflow.", k=[2, 3, 4, 5])
def f(s, k):
    number = (s * 10 ** P[::-1]).sum(1) * k
    return number[:, None] // 10 ** P[::-1] % 10


@kind("nesting depth", "Depth after this position when values below a open a bracket, values of b or more close one, and depth never drops below 0.", a=[4, 5, 6], b=[6, 7, 8])
def f(s, a, b):
    out, depth = np.empty_like(s), np.zeros(len(s), int)
    for i in range(N):
        depth = np.maximum(depth + (s[:, i] < a) - (s[:, i] >= b), 0)
        out[:, i] = depth
    return out


@kind("extreme of the segment", "Values of at most c separate segments and stay; every other value becomes the maximum (or minimum) of its segment.", end=ENDS, c=[0, 1, 2, 3])
def f(s, end, c):
    cut = s <= c
    part = cut.cumsum(1)
    same = equal(part) & ~cut[:, None, :]
    t = np.broadcast_to(s[:, None, :], same.shape)
    return np.where(cut, s, np.where(same, t, -1).max(2) if end == "max" else np.where(same, t, 99).min(2))


@kind("sum with restarts", "Running sum modulo 10 that starts again at every value of at most c.", c=[1, 2, 3, 4])
def f(s, c):
    part = (s <= c).cumsum(1)
    return ((equal(part) & (OTHER <= OWN)) * s[:, None, :]).sum(2) % 10


@kind("value of the longest run", "Every position gets the value of the longest block of equal adjacent values, the first (or last) such block on a tie.", tie=["first", "last"])
def f(s, tie):
    n = equal(starts(s).cumsum(1)).sum(2)
    q = n.argmax(1) if tie == "first" else N - 1 - n[:, ::-1].argmax(1)
    return spread(s[np.arange(len(s)), q])


@kind("second place", "Every position gets the second largest (or second smallest) different value, or the only value if all are equal.", end=ENDS)
def f(s, end):
    t = s if end == "max" else 9 - s
    top = t.max(1, keepdims=True)
    second = np.where(t < top, t, -1).max(1)
    second = np.where(second < 0, top[:, 0], second)
    return spread(second if end == "max" else 9 - second)


@kind("next value in size", "The smallest value in the sequence above the own value (or the largest below it), the own value if there is none.", way=["above", "below"])
def f(s, way):
    t = s if way == "above" else 9 - s
    o = np.broadcast_to(t[:, None, :], (len(t), N, N))
    best = np.where(o > t[:, :, None], o, 99).min(2)
    best = np.where(best == 99, t, best)
    return best if way == "above" else 9 - best


@kind("swap the extremes", "Exchange the first maximum with the first minimum and leave everything else in place.")
def f(s):
    out, r = s.copy(), np.arange(len(s))
    out[r, s.argmax(1)], out[r, s.argmin(1)] = s.min(1), s.max(1)
    return out


@kind("one bubble pass", "One left-to-right pass of bubble sort, which swaps each adjacent pair that is in the wrong order.", order=["ascending", "descending"])
def f(s, order):
    t = s if order == "ascending" else 9 - s
    top = np.maximum.accumulate(t, 1)
    out = np.concatenate([np.minimum(top[:, :-1], t[:, 1:]), top[:, -1:]], 1)
    return out if order == "ascending" else 9 - out


@kind("sort one part", "Sort the first (or last) k values in ascending order and leave the others in place.", side=SIDES, k=[3, 4, 5, 6])
def f(s, side, k):
    out, part = s.copy(), slice(0, k) if side == "left" else slice(N - k, N)
    out[:, part] = np.sort(s[:, part], 1)
    return out


@kind("odd and even apart", "All odd values first and then all even values (or the reverse), each group in its original order.", lead=["odd", "even"])
def f(s, lead):
    return np.take_along_axis(s, np.argsort(s % 2 != (lead == "odd"), 1, kind="stable"), 1)


@kind("sort by frequency", "Sort the values by how often they occur, most frequent first, and smaller values first on a tie.")
def f(s):
    n = np.take_along_axis(tally(s), s, 1)
    return np.sort((N - n) * V + s, 1) % V


@kind("toggle complement", "Every c switches between copying and writing 9 minus the value for the positions after it.", c=list(range(10)))
def f(s, c):
    hit = s == c
    return np.where((hit.cumsum(1) - hit) % 2 == 1, 9 - s, s)


@kind("distance to the extreme", "How far the value lies below the maximum (or above the minimum) of the whole sequence.", end=ENDS)
def f(s, end):
    return s.max(1, keepdims=True) - s if end == "max" else s - s.min(1, keepdims=True)


@kind("local vote", "The most common value at most two positions away, the own value if it ties for that, otherwise the smallest on a tie.")
def f(s):
    n = ((np.abs(OTHER - OWN) <= 2)[None, :, :, None] & (s[:, None, :, None] == np.arange(V))).sum(2)
    own = np.take_along_axis(n, s[:, :, None], 2)[:, :, 0]
    return np.where(own == n.max(2), s, n.argmax(2))


@kind("keep the unique", "Keep a value that occurs exactly once in the sequence and replace repeated values by 0.")
def f(s):
    return np.where(equal(s).sum(2) == 1, s, 0)


@kind("first repeat", "Every position gets the first value, reading from one end, that had already occurred, or 0 if all values differ.", side=SIDES)
def f(s, side):
    t = s if side == "left" else s[:, ::-1]
    again = (equal(t) & (OTHER < OWN)).any(2)
    return spread(np.where(again.any(1), t[np.arange(len(t)), again.argmax(1)], 0))


@kind("smallest missing", "The smallest value of at least c that has not occurred up to here, which is at most 9 for the c used.", c=[0, 1])
def f(s, c):
    out, seen, r = np.empty_like(s), np.zeros((len(s), V), bool), np.arange(len(s))
    for i in range(N):
        seen[r, s[:, i]] = True
        out[:, i] = c + (~seen[:, c:]).argmax(1)
    return out


@kind("steps so far", "How often the value rose (or fell) from one position to the next up to here.", way=["rose", "fell"])
def f(s, way):
    d = np.diff(s, axis=1, prepend=s[:, :1])
    return (d > 0 if way == "rose" else d < 0).cumsum(1)


@kind("extrapolate", "Continue the straight line from the previous value through this one by one step, clipped to 0..9; position 0 is unchanged.")
def f(s):
    return np.clip(s + np.diff(s, axis=1, prepend=s[:, :1]), 0, 9)


@kind("partners for a total", "How many other positions hold a value that adds up to T with the own value.", T=[6, 7, 8, 9, 10, 11, 12])
def f(s, T):
    return ((s[:, None, :] + s[:, :, None] == T) & (OTHER != OWN)).sum(2)


@kind("write twice", "Write every value of at least c twice in a row, pushing the rest right and dropping what leaves the sequence.", c=[5, 6, 7, 8])
def f(s, c):
    begin = P + (s >= c).cumsum(1) - (s >= c)                               # where each value is written first
    return last(begin[:, None, :] <= OWN, s, 0)


@kind("trapped water", "Depth of rain water above the position when the values are the heights of a wall profile.")
def f(s):
    left, right = np.maximum.accumulate(s, 1), np.maximum.accumulate(s[:, ::-1], 1)[:, ::-1]
    return np.minimum(left, right) - s


@kind("wait for larger", "How many positions until the next larger (or smaller) value, 0 if none follows.", what=["larger", "smaller"])
def f(s, what):
    o, own = s[:, None, :], s[:, :, None]
    hit = (o > own if what == "larger" else o < own) & (OTHER > OWN)
    return np.where(hit.any(2), hit.argmax(2) - P, 0)


@kind("best profit so far", "The largest gain from any earlier value to any later one within the part up to here, at least 0.")
def f(s):
    return np.maximum.accumulate(s - np.minimum.accumulate(s, 1), 1)


@kind("orient", "Reverse the whole sequence if its first value is larger (or smaller) than its last one.", when=["larger", "smaller"])
def f(s, when):
    turn = s[:, 0] > s[:, -1] if when == "larger" else s[:, 0] < s[:, -1]
    return np.where(turn[:, None], s[:, ::-1], s)


@kind("block extreme", "Cut the sequence into blocks of k positions and give each position the maximum (or minimum) of its block.", k=[2, 4], end=ENDS)
def f(s, k, end):
    t = s.reshape(len(s), N // k, k)
    return np.repeat(t.max(2) if end == "max" else t.min(2), k, 1)


@kind("where first seen", "The position of the first (or last) occurrence of the own value in the sequence.", which=["first", "last"])
def f(s, which):
    e = equal(s)
    return e.argmax(2) if which == "first" else N - 1 - e[:, :, ::-1].argmax(2)


@kind("number by appearance", "Rename the values 0, 1, 2, ... in the order in which they first appear.")
def f(s):
    e = equal(s)
    new = ~(e & (OTHER < OWN)).any(2)
    return np.take_along_axis(new.cumsum(1) - 1, e.argmax(2), 1)


@kind("previous of same parity", "The closest earlier value that is odd or even like the own value, the own value if there is none.")
def f(s):
    return last(equal(s % 2) & (OTHER < OWN), s, s)


@kind("keep above average", "Keep values that are at least the average of the sequence and replace the others by 0.")
def f(s):
    return np.where(N * s >= s.sum(1, keepdims=True), s, 0)


@kind("values in between", "How many positions hold a value strictly between the own value and the next one, the last position looking at the first.")
def f(s):
    t = np.roll(s, -1, 1)
    low, high = np.minimum(s, t)[:, :, None], np.maximum(s, t)[:, :, None]
    return ((s[:, None, :] > low) & (s[:, None, :] < high)).sum(2)


@kind("smooth by one", "Raise a value by 1 if both neighbours are larger, lower it by 1 if both are smaller; the ends stay unchanged.")
def f(s):
    out, a, b, c = s.copy(), s[:, :-2], s[:, 1:-1], s[:, 2:]
    out[:, 1:-1] += ((a > b) & (c > b)).astype(int) - ((a < b) & (c < b))
    return out


@kind("spread of own value", "Distance between the first and the last occurrence of the own value.")
def f(s):
    e = equal(s)
    return N - 1 - e[:, :, ::-1].argmax(2) - e.argmax(2)


@kind("sum of the smaller", "Sum modulo 10 of all values in the sequence that are smaller (or larger) than the own value.", what=["smaller", "larger"])
def f(s, what):
    o, own = s[:, None, :], s[:, :, None]
    return ((o < own if what == "smaller" else o > own) * o).sum(2) % 10


@kind("longest climb", "Length of the longest strictly rising (or falling) subsequence, gaps allowed, that ends here.", way=["rising", "falling"])
def f(s, way):
    t, out = s if way == "rising" else -s, np.ones_like(s)
    for i in range(1, N):
        out[:, i] = 1 + np.where(t[:, :i] < t[:, i:i + 1], out[:, :i], 0).max(1)
    return out


@kind("hold until big change", "Hold the first value and switch to the current value only when it differs from the held one by at least c.", c=[2, 3, 4, 5])
def f(s, c):
    out = s.copy()
    for i in range(1, N):
        out[:, i] = np.where(np.abs(s[:, i] - out[:, i - 1]) >= c, s[:, i], out[:, i - 1])
    return out


@kind("clip between the ends", "Limit every value to the range spanned by the first and the last value of the sequence.")
def f(s):
    a, b = s[:, :1], s[:, -1:]
    return np.clip(s, np.minimum(a, b), np.maximum(a, b))


del f
