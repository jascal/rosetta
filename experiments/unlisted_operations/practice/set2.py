"""60 kinds of sequence operation (8 positions, values 0..9) used as a practice set. numpy only.

KINDS: name -> one-sentence description. draw(name, rng) -> (name, *parameters). apply(op, s, x) -> int array [sequences, 8].
"""
import numpy as np

N, V = 8, 10
P = np.arange(N)
EARLIER = P[None, :] < P[:, None]                       # [position, other position]
OTHER = ~np.eye(N, dtype=bool)

# name -> (description, options for each parameter)
_SPEC = {
    "practice running total": ("The sum of all values so far, modulo m.", [(5, 7, 10)]),
    "practice circular gap": ("The absolute difference between my value and the value k places further on, wrapping round.", [range(1, 8)]),
    "practice steps to same value": ("How many steps away the nearest equal value before (or after) me is, 0 if there is none.", [("before", "after")]),
    "practice distinct so far": ("How many different values occur up to and including me, read from the left or from the right.", [("left", "right")]),
    "practice dense rank": ("How many different values in the sequence are smaller (or larger) than mine.", [("smaller", "larger")]),
    "practice commonest value": ("The value occurring most often in the sequence, ties going to the smallest (or largest) such value.", [("smallest", "largest")]),
    "practice run length": ("The length of the block of equal adjacent values I belong to.", []),
    "practice drop duplicates": ("Keep only the first (or last) occurrence of each value, close up to the left and pad with 0.", [("first", "last")]),
    "practice partition": ("Move all values below t to the front and the others behind them, keeping the order inside both groups.", [range(3, 8)]),
    "practice reverse blocks": ("Cut the sequence into blocks of b places and reverse each block.", [(2, 3, 4, 5)]),
    "practice swap extremes": ("Exchange the first occurrence of the largest value with the first occurrence of the smallest value.", []),
    "practice rotate by key": ("Rotate the sequence to the left by the value standing at position k.", [range(8)]),
    "practice pointer read": ("Use my value plus c, modulo 8, as the position to read from.", [range(8)]),
    "practice jump": ("Jump as many places as my value says to the right (or left), wrapping round, and read there.", [("right", "left")]),
    "practice fill blanks": ("Values below t are blanks and are overwritten by the last non-blank value before them, or 0 if there is none.", [range(3, 8)]),
    "practice nesting depth": ("Values of at least t open a bracket and the others close one if any is open; give the number open after me.", [range(3, 6)]),
    "practice stack top": ("Values of at least t are pushed on a stack and any other value pops it; give the top after me, 0 if empty.", [range(3, 6)]),
    "practice keep peaks": ("Keep values that are strictly larger (or smaller) than each adjacent value and replace the rest by 0.", [("larger", "smaller")]),
    "practice sorting displacement": ("How many places my element moves when the sequence is stably sorted up (or down).", [("up", "down")]),
    "practice sorted origin": ("At place i, the original position of the i-th element of the stably sorted sequence, sorted up (or down).", [("up", "down")]),
    "practice what followed last time": ("The value that came right after the latest earlier occurrence of my value, else my own value (or 0).", [("own", "zero")]),
    "practice median of three": ("The median of my value and its two adjacent values, the two ends staying unchanged.", []),
    "practice running mean": ("The mean, rounded down, of all values up to me from the left (or from the right).", [("left", "right")]),
    "practice sort blocks": ("Cut the sequence into blocks of b places and sort each block up (or down).", [(2, 3, 4), ("up", "down")]),
    "practice sort one parity": ("Sort the even (or odd) values among the places they occupy, leaving the other values where they are.", [("even", "odd")]),
    "practice next value in size": ("The smallest value in the sequence above mine (or the largest below mine), else my own.", [("above", "below")]),
    "practice closest in value": ("The smallest absolute difference between my value and the value at any other position.", []),
    "practice pair partners": ("How many other positions hold a value that together with mine sums to at least t.", [range(7, 13)]),
    "practice order by frequency": ("Sort by how often each value occurs, commonest (or rarest) first, equal counts by smaller value.", [("commonest", "rarest")]),
    "practice run length code": ("Write each block of equal adjacent values as value then length, one after another, cut to 8 places and padded with 0.", []),
    "practice delete and close up": ("Delete all values below t (or at least t), close up to the left and pad with 0.", [range(4, 8), ("below", "at least")]),
    "practice double up": ("Write every even (or odd) value twice in a row, pushing the rest to the right and off the end.", [("even", "odd")]),
    "practice riffle": ("Interleave the first half with the second half like a card shuffle (or undo such a shuffle).", [("riffle", "undo")]),
    "practice distance to value": ("The distance to the nearest position holding the value c, 9 if it occurs nowhere.", [range(10)]),
    "practice reverse words": ("Values of at least t are separators that stay in place, and each stretch between separators is reversed.", [range(6, 10)]),
    "practice segment maximum": ("A new segment starts at every value below t; give the largest value of my segment.", [range(2, 6)]),
    "practice streak": ("The length of the strictly rising (or never falling) streak of adjacent values that ends at me.", [("rising", "not falling")]),
    "practice multiply number": ("Read the sequence as an 8-digit number, multiply it by m and give the last 8 digits.", [range(2, 10)]),
    "practice switch": ("Every value of at least t flips a switch that starts off; show my value if the switch is on after me, else 0.", [range(4, 9)]),
    "practice previous different value": ("The nearest value before (or after) me that differs from mine, else my own.", [("before", "after")]),
    "practice bubble pass": ("One left-to-right pass of bubble sort, swapping adjacent values that are out of order for sorting up (or down).", [("up", "down")]),
    "practice place in tokens": ("The first (or last) position at which my value occurs in the original tokens, 9 if it does not occur.", [("first", "last")]),
    "practice clamp between ends": ("Limit every value to the range spanned by the first and the last value.", []),
    "practice flip in range": ("Mirror every value within the range of the sequence, so the largest becomes the smallest and vice versa.", []),
    "practice distance from mean": ("The absolute difference between my value and the mean of the sequence rounded down.", []),
    "practice blank by repetition": ("Replace the values that occur only once (or the ones that occur repeatedly) by 0.", [("once", "repeatedly")]),
    "practice distance to extreme": ("The distance from me to the first position of the largest (or smallest) value.", [("largest", "smallest")]),
    "practice local spread": ("The largest minus the smallest value among the positions at most r places from me.", [(1, 2, 3)]),
    "practice direction changes": ("How many steps between adjacent values up to me went down (or up, or were not flat).", [("down", "up", "not flat")]),
    "practice conditional reversal": ("Reverse the whole sequence if the first value is larger (or smaller) than the last, else leave it.", [("larger", "smaller")]),
    "practice sorted set": ("List the different values that occur in rising (or falling) order and pad with 0.", [("rising", "falling")]),
    "practice restarting total": ("A running total that starts again from the current value whenever it would exceed 9.", []),
    "practice neighbour sum": ("The sum of the two adjacent values modulo 10, a missing neighbour counting as 0.", []),
    "practice next free value": ("Count up from my value, wrapping from 9 to 0, to the first value that does not occur in the sequence.", []),
    "practice remainder": ("Read the digits up to me as one decimal number and give its remainder on division by m.", [(6, 7, 8)]),
    "practice key lookup": ("Positions 0, 2, 4, 6 hold keys, each followed by its value; look up my value as a key (first or last match), else keep it.", [("first", "last")]),
    "practice reuse distance": ("How many different values occurred since the last time my value was seen, 9 if it is new.", []),
    "practice keep records": ("Keep a value only if it is larger than everything before it, else 0 (or smaller than everything before it, else 9).", [("larger", "smaller")]),
    "practice wave order": ("Alternate smallest, largest, second smallest, second largest and so on (or starting with the largest).", [("smallest", "largest")]),
    "practice same parity": ("The nearest value before (or after) me that is even if mine is even and odd if mine is odd, else my own.", [("before", "after")]),
}
KINDS = {name: text for name, (text, _) in _SPEC.items()}


def draw(name, rng):
    out = [name]
    for options in _SPEC[name][1]:
        v = options[int(rng.integers(len(options)))]
        out.append(v if isinstance(v, str) else int(v))
    return tuple(out)


def _take(s, q):
    return np.take_along_axis(s, np.broadcast_to(q, s.shape), 1)


def _order(key):
    return np.argsort(key, 1, kind="stable")


def _pack(s, keep, fill=0):
    """Kept elements moved to the left in order, the rest filled."""
    return np.where(P < keep.sum(1)[:, None], _take(s, _order(~keep)), fill)


def _last(hit):
    """Largest other position with a hit, -1 if none; hit is [sequence, position, other position]."""
    return np.where(hit, P, -1).max(2)


def _first(hit):
    """Smallest other position with a hit, 8 if none."""
    return np.where(hit, P, N).min(2)


def _nearest_value(s, hit, way):
    q = _last(hit & EARLIER) if way == "before" else _first(hit & EARLIER.T)
    found = (q >= 0) & (q < N)
    return np.where(found, _take(s, np.where(found, q, 0)), s)


def _group(start):
    """[n, position, other position]: same segment, where start marks the first position of each segment."""
    label = np.cumsum(start, 1)
    return label[:, :, None] == label[:, None, :]


def _scan(f, s, *state):
    """Run f(column, *state) -> (output, *state) from left to right."""
    out = np.empty_like(s)
    for i in range(N):
        out[:, i], *state = f(s[:, i], *state)
    return out


def apply(op, s, x):
    name, *a = op
    s = np.array(s, dtype=np.int64)                                        # a private copy
    x = np.asarray(x)
    k = name.removeprefix("practice ")
    a0 = a[0] if a else None
    n = len(s)
    me, it = s[:, :, None], s[:, None, :]                                  # [sequence, position, other position]
    zero = np.zeros(n, np.int64)
    new = np.ones(s.shape, bool)                                           # differs from the left neighbour
    new[:, 1:] = s[:, 1:] != s[:, :-1]

    if k == "running total":
        return np.cumsum(s, 1) % a0
    if k == "circular gap":
        return np.abs(s - s[:, (P + a0) % N])
    if k == "steps to same value":
        q = _last((me == it) & EARLIER) if a0 == "before" else _first((me == it) & EARLIER.T)
        return np.where((q >= 0) & (q < N), np.abs(q - P), 0)
    if k == "distinct so far":
        fresh = ~((me == it) & (EARLIER if a0 == "left" else EARLIER.T)).any(2)
        return np.cumsum(fresh, 1) if a0 == "left" else np.cumsum(fresh[:, ::-1], 1)[:, ::-1]
    if k == "dense rank":
        fresh = ~((me == it) & EARLIER).any(2)
        return ((it < me if a0 == "smaller" else it > me) & fresh[:, None, :]).sum(2)
    if k == "commonest value":
        count = (me == it).sum(2)
        return np.repeat(_take(s, (count * 10 + (9 - s if a0 == "smallest" else s)).argmax(1)[:, None])[:, :1], N, 1)
    if k == "run length":
        return _group(new).sum(2)
    if k == "drop duplicates":
        return _pack(s, ~((me == it) & (EARLIER if a0 == "first" else EARLIER.T)).any(2))
    if k == "partition":
        return _take(s, _order(s >= a0))
    if k == "reverse blocks":
        start = P // a0 * a0
        return s[:, start + np.minimum(start + a0, N) - 1 - P]
    if k == "swap extremes":
        hi, lo, r = s.argmax(1), s.argmin(1), np.arange(n)
        out = s.copy()
        out[r, hi], out[r, lo] = s[r, lo], s[r, hi]
        return out
    if k == "rotate by key":
        return _take(s, (P + s[:, a0:a0 + 1]) % N)
    if k == "pointer read":
        return _take(s, (s + a0) % N)
    if k == "jump":
        return _take(s, (P + s if a0 == "right" else P - s) % N)
    if k == "fill blanks":
        def f(v, held):
            held = np.where(v >= a0, v, held)
            return held, held
        return _scan(f, s, zero)
    if k == "nesting depth":
        def f(v, d):
            d = np.maximum(d + np.where(v >= a0, 1, -1), 0)
            return d, d
        return _scan(f, s, zero)
    if k == "stack top":
        stack, r = np.zeros((n, N + 1), np.int64), np.arange(n)            # stack[:, 0] stays 0: the empty stack
        def f(v, d):
            push = v >= a0
            d = np.maximum(d + np.where(push, 1, -1), 0)
            stack[r[push], d[push]] = v[push]
            return stack[r, d], d
        return _scan(f, s, zero)
    if k == "keep peaks":
        beats = np.greater if a0 == "larger" else np.less
        good = np.ones(s.shape, bool)
        good[:, 1:] &= beats(s[:, 1:], s[:, :-1])
        good[:, :-1] &= beats(s[:, :-1], s[:, 1:])
        return np.where(good, s, 0)
    if k == "sorting displacement":
        return np.abs(_order(_order(s if a0 == "up" else -s)) - P)
    if k == "sorted origin":
        return _order(s if a0 == "up" else -s)
    if k == "what followed last time":
        q = _last((me == it) & EARLIER)
        return np.where(q >= 0, _take(s, np.minimum(q + 1, N - 1)), s if a0 == "own" else 0)
    if k == "median of three":
        return np.median(np.stack([s[:, np.maximum(P - 1, 0)] , s, s[:, np.minimum(P + 1, N - 1)]]), 0).astype(np.int64)
    if k == "running mean":
        return np.cumsum(s, 1) // (P + 1) if a0 == "left" else (np.cumsum(s[:, ::-1], 1) // (P + 1))[:, ::-1]
    if k == "sort blocks":
        return _take(s, _order(P // a0 * 100 + (s if a[1] == "up" else -s)))
    if k == "sort one parity":
        chosen = s % 2 == (a0 == "odd")
        ranked = np.sort(np.where(chosen, s, 99), 1)
        return np.where(chosen, _take(ranked, np.maximum(np.cumsum(chosen, 1) - 1, 0)), s)
    if k == "next value in size":
        best = np.where(it > me, it, 99).min(2) if a0 == "above" else np.where(it < me, it, -1).max(2)
        return np.where((best >= 0) & (best < 99), best, s)
    if k == "closest in value":
        return np.where(OTHER, np.abs(me - it), 99).min(2)
    if k == "pair partners":
        return ((me + it >= a0) & OTHER).sum(2)
    if k == "order by frequency":
        count = (me == it).sum(2)
        return _take(s, _order((-count if a0 == "commonest" else count) * 100 + s))
    if k == "run length code":
        values, sizes = _pack(s, new), _pack(_group(new).sum(2), new)
        return np.stack([values, sizes], 2).reshape(n, 2 * N)[:, :N]
    if k == "delete and close up":
        return _pack(s, s >= a0 if a[1] == "below" else s < a0)
    if k == "double up":
        twice = np.repeat(s, 2, 1)
        keep = np.ones(twice.shape, bool)
        keep[:, 1::2] = s % 2 == (a0 == "odd")
        return np.take_along_axis(twice, _order(~keep), 1)[:, :N]
    if k == "riffle":
        return s[:, P // 2 + P % 2 * 4] if a0 == "riffle" else s[:, P * 2 % N + P // 4]
    if k == "distance to value":
        return np.where(it == a0, np.abs(P - P[:, None]), 9).min(2)
    if k == "reverse words":
        wall = s >= a0
        start = wall.copy()
        start[:, 0] = True
        start[:, 1:] |= wall[:, :-1]                                       # a separator is a segment of its own
        same = _group(start)
        return _take(s, _first(same) + _last(same) - P)
    if k == "segment maximum":
        return np.where(_group(s < a0), it, -1).max(2)
    if k == "streak":
        go = np.zeros(s.shape, bool)
        go[:, 1:] = s[:, 1:] > s[:, :-1] if a0 == "rising" else s[:, 1:] >= s[:, :-1]
        return P - np.maximum.accumulate(np.where(go, 0, P), 1) + 1
    if k == "multiply number":
        tens = 10 ** P[::-1]
        return ((s * tens).sum(1) * a0)[:, None] // tens % 10
    if k == "switch":
        return np.where(np.cumsum(s >= a0, 1) % 2 == 1, s, 0)
    if k == "previous different value":
        return _nearest_value(s, me != it, a0)
    if k == "bubble pass":
        out = s.copy()
        for i in range(N - 1):
            lo, hi = np.minimum(out[:, i], out[:, i + 1]), np.maximum(out[:, i], out[:, i + 1])
            out[:, i], out[:, i + 1] = (lo, hi) if a0 == "up" else (hi, lo)
        return out
    if k == "place in tokens":
        hit = me == x[:, None, :]
        q = _first(hit) if a0 == "first" else _last(hit)
        return np.where(hit.any(2), q, 9)
    if k == "clamp between ends":
        return np.clip(s, np.minimum(s[:, :1], s[:, -1:]), np.maximum(s[:, :1], s[:, -1:]))
    if k == "flip in range":
        return s.max(1, keepdims=True) + s.min(1, keepdims=True) - s
    if k == "distance from mean":
        return np.abs(s - s.sum(1, keepdims=True) // N)
    if k == "blank by repetition":
        once = (me == it).sum(2) == 1
        return np.where(once if a0 == "once" else ~once, 0, s)
    if k == "distance to extreme":
        return np.abs(P - (s.argmax(1) if a0 == "largest" else s.argmin(1))[:, None])
    if k == "local spread":
        near = np.abs(P - P[:, None]) <= a0
        return np.where(near, it, -1).max(2) - np.where(near, it, 99).min(2)
    if k == "direction changes":
        step = np.diff(s, axis=1, prepend=s[:, :1])
        return np.cumsum({"down": step < 0, "up": step > 0, "not flat": step != 0}[a0], 1)
    if k == "conditional reversal":
        flip = s[:, 0] > s[:, -1] if a0 == "larger" else s[:, 0] < s[:, -1]
        return np.where(flip[:, None], s[:, ::-1], s)
    if k == "sorted set":
        r = np.sort(s, 1) if a0 == "rising" else np.sort(s, 1)[:, ::-1]
        keep = np.ones(s.shape, bool)
        keep[:, 1:] = r[:, 1:] != r[:, :-1]
        return _pack(r, keep)
    if k == "restarting total":
        def f(v, t):
            t = np.where(t + v > 9, v, t + v)
            return t, t
        return _scan(f, s, zero)
    if k == "neighbour sum":
        wide = np.pad(s, ((0, 0), (1, 1)))
        return (wide[:, :-2] + wide[:, 2:]) % 10
    if k == "next free value":
        used = (it[:, :, :, None] == np.arange(V)).any(2)[:, 0]             # [sequence, value]
        ahead = (s[:, :, None] + np.arange(V)) % V
        free = ~used[np.arange(n)[:, None, None], ahead]
        return (s + free.argmax(2)) % V
    if k == "remainder":
        def f(v, r):
            r = (10 * r + v) % a0
            return r, r
        return _scan(f, s, zero)
    if k == "key lookup":
        hit = (me == it) & (P % 2 == 0)
        q = _first(hit) if a0 == "first" else _last(hit)
        return np.where(hit.any(2), _take(s, np.clip(q + 1, 0, N - 1)), s)
    if k == "reuse distance":
        q = _last((me == it) & EARLIER)
        # j is counted when it lies between and is the last occurrence of its value before me
        nxt = _first((me == it) & EARLIER.T)
        inside = (P > q[:, :, None]) & EARLIER & (nxt[:, None, :] >= P[:, None])
        return np.where(q >= 0, inside.sum(2), 9)
    if k == "keep records":
        beaten = ((it >= me if a0 == "larger" else it <= me) & EARLIER).any(2)
        return np.where(beaten, 0 if a0 == "larger" else 9, s)
    if k == "wave order":
        r = np.sort(s, 1) if a0 == "smallest" else np.sort(s, 1)[:, ::-1]
        return r[:, np.where(P % 2 == 0, P // 2, N - 1 - P // 2)]
    if k == "same parity":
        return _nearest_value(s, me % 2 == it % 2, a0)
    raise KeyError(name)
