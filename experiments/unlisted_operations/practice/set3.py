"""Validation set: 60 kinds of sequence operation (8 positions, values 0..9). apply(op, s, x) rewrites s; x is the original tokens."""
import numpy as np

N, V = 8, 10
P = np.arange(N)
J, I = P[None, :], P[:, None]                       # pair arrays are [sequence, position i, other position j]


# ---------- helpers ----------
def _pairs(s):
    return s[:, :, None], s[:, None, :]             # own value, other value


def _counts(s):
    return (s[:, :, None] == np.arange(V)).sum(1)   # [sequence, value]


def _wide(v):
    return np.repeat(v[:, None], N, 1)


def _take(s, idx):
    return np.take_along_axis(s, idx, 1)


def _pack(s, keep, fill):
    out = _take(s, np.argsort(~keep, 1, kind="stable"))
    return np.where(P < keep.sum(1)[:, None], out, fill)


def _last(hit):
    """Latest position <= i where hit, else -1."""
    return np.maximum.accumulate(np.where(hit, P, -1), 1)


def _next(hit):
    """Earliest position >= i where hit, else N."""
    return np.minimum.accumulate(np.where(hit, P, N)[:, ::-1], 1)[:, ::-1]


def _scan(s, step, start=0):
    """Left-to-right state machine; the output is the state after each position."""
    out, state = np.empty_like(s), np.full(len(s), start, s.dtype)
    for i in range(N):
        state = step(state, s[:, i])
        out[:, i] = state
    return out


def _left(s):
    return s[:, np.maximum(P - 1, 0)]


def _right(s):
    return s[:, np.minimum(P + 1, N - 1)]


# ---------- operations: f(s, x, *parameters) ----------
def running_total(s, x, m, way):
    return (s.cumsum(1) if way == "before" else s[:, ::-1].cumsum(1)[:, ::-1]) % m


def local_mean(s, x, r):
    near = np.abs(J - I) <= r
    return (s @ near.T.astype(s.dtype)) // near.sum(1)


def median_three(s, x):
    a, b = _left(s), _right(s)
    return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), s))


def distinct_so_far(s, x):
    a, b = _pairs(s)
    return (~((a == b) & (J < I)).any(2)).cumsum(1)


def gap_since_same(s, x):
    a, b = _pairs(s)
    last = np.where((a == b) & (J < I), J, -1).max(2)
    return np.where(last >= 0, P - last, 0)


def what_followed(s, x):
    a, b = _pairs(s)
    last = np.where((a == b) & (J < I), J, -1).max(2)
    return np.where(last >= 0, _take(s, last + 1), s)


def _run_bounds(s):
    change = np.ones(s.shape, bool)
    change[:, 1:] = s[:, 1:] != s[:, :-1]
    end = np.ones(s.shape, bool)
    end[:, :-1] = change[:, 1:]
    return _last(change), _next(end)


def run_length(s, x):
    a, b = _run_bounds(s)
    return b - a + 1


def delete_parity(s, x, parity, fill):
    return _pack(s, s % 2 != parity, fill)


def partition(s, x, t, way):
    first = s >= t if way == "large first" else s < t
    return _take(s, np.argsort(~first, 1, kind="stable"))


def first_copies(s, x, fill):
    a, b = _pairs(s)
    return _pack(s, ~((a == b) & (J < I)).any(2), fill)


def most_common(s, x, tie):
    c = _counts(s)
    return _wide(c.argmax(1) if tie == "smallest" else V - 1 - c[:, ::-1].argmax(1))


def first_unique(s, x, default):
    a, b = _pairs(s)
    once = (a == b).sum(2) == 1
    return _wide(np.where(once.any(1), s[np.arange(len(s)), once.argmax(1)], default))


def reverse_blocks(s, x, k):
    start = P // k * k
    return s[:, start + np.minimum(start + k, N) - 1 - P]


def shuffle(s, x, how):
    halves = np.array([0, 4, 1, 5, 2, 6, 3, 7])
    return s[:, halves if how == "interleave" else np.argsort(halves)]


def pointer(s, x):
    return _take(s, s % N)


def rotate_by_value(s, x, p):
    return _take(s, (P + s[:, p:p + 1]) % N)


def first_place(s, x):
    a, b = _pairs(s)
    return (a == b).argmax(2)


def dense_rank(s, x):
    present = _counts(s) > 0
    return _take(present.cumsum(1), s) - 1


def records(s, x, which, fill):
    a, b = _pairs(s)
    beaten = (b >= a) if which == "high" else (b <= a)
    return np.where((beaten & (J < I)).any(2), fill, s)


def peaks(s, x, fill):
    a, b = _pairs(s)
    return np.where(((b >= a) & (np.abs(J - I) == 1)).any(2), fill, s)


def moves_so_far(s, x, way):
    a = _left(s)
    return (s > a if way == "up" else s < a).cumsum(1)


def hold_large(s, x, t):
    last = _last(s >= t)
    return np.where(last >= 0, _take(s, np.maximum(last, 0)), s)


def since_reset(s, x, t):
    return P - _last(s <= t)


def _same_segment(sep):
    c = sep.cumsum(1)
    return (c[:, :, None] == c[:, None, :]) & ~sep[:, :, None] & ~sep[:, None, :]


def segment_max(s, x, t):
    sep = s <= t
    return np.where(sep, s, np.where(_same_segment(sep), s[:, None, :], -1).max(2))


def reverse_segments(s, x, t):
    sep = s >= t
    return np.where(sep, s, _take(s, np.where(sep, P, _last(sep) + _next(sep) - P)))


def nesting_depth(s, x, a, b):
    return _scan(s, lambda c, v: np.maximum(c + (v <= a) - (v >= b), 0))


def toggle(s, x, t, fill):
    return np.where((s >= t).cumsum(1) % 2 == 1, s, fill)


def blank_repeats(s, x, fill):
    a, b = _pairs(s)
    return np.where(((a == b) & (J < I)).any(2), fill, s)


def swap_extremes(s, x):
    hi, lo = s.max(1, keepdims=True), s.min(1, keepdims=True)
    return np.where(s == hi, lo, np.where(s == lo, hi, s))


def sum_of_larger(s, x):
    a, b = _pairs(s)
    return np.where(b > a, b, 0).sum(2) % 10


def has_partner(s, x, total, fill):
    a, b = _pairs(s)
    return np.where(((a + b == total) & (I != J)).any(2), s, fill)


def closest_value(s, x):
    a, b = _pairs(s)
    score = np.where(a == b, 99, 2 * np.abs(a - b) + (b > a))
    return np.where((a != b).any(2), _take(s, score.argmin(2)), s)


def distance_to(s, x, v):
    return np.where(s[:, None, :] == v, np.abs(I - J), 9).min(2)


def times_number(s, x, m):
    power = 10 ** P[::-1]
    return ((s @ power) * m)[:, None] // power % 10


def bubble_pass(s, x):
    high = np.maximum.accumulate(s, 1)
    out = high.copy()
    out[:, :-1] = np.minimum(high[:, :-1], s[:, 1:])
    return out


def step_toward(s, x, side):
    return s + np.sign((_left(s) if side == "left" else _right(s)) - s)


def leaky_counter(s, x, t):
    return _scan(s, lambda c, v: np.maximum(np.where(v >= t, c + 1, c - 1), 0))


def reverse_if(s, x, p, t):
    return np.where(s[:, p:p + 1] >= t, s[:, ::-1], s)


def longest_run_value(s, x):
    return _wide(s[np.arange(len(s)), run_length(s, x).argmax(1)])


def span_of_value(s, x):
    a, b = _pairs(s)
    same = a == b
    return N - 1 - same[:, :, ::-1].argmax(2) - same.argmax(2)


def range_so_far(s, x):
    return np.maximum.accumulate(s, 1) - np.minimum.accumulate(s, 1)


def frequency_sort(s, x):
    key = -_take(_counts(s), s) * V + s
    return _take(s, np.argsort(key, 1, kind="stable"))


def direction(s, x):
    return np.sign(s - _left(s)) + 1


def climb_length(s, x):
    drop = s < _left(s)
    drop[:, 0] = True
    return P - _last(drop) + 1


def fill_missing(s, x, t):
    ok = s >= t
    a, b = _last(ok), _next(ok)
    left, right = _take(s, np.maximum(a, 0)), _take(s, np.minimum(b, N - 1))
    left, right = np.where(a < 0, right, left), np.where(b >= N, left, right)
    return np.where(ok.any(1)[:, None], (left + right) // 2, s)


def visible_left(s, x):
    out = np.zeros_like(s)
    for i in range(1, N):
        high = np.full(len(s), -1)
        for j in range(i - 1, -1, -1):
            out[:, i] += s[:, j] > high
            high = np.maximum(high, s[:, j])
    return out


def wait_for_larger(s, x):
    a, b = _pairs(s)
    hit = (b > a) & (J > I)
    return np.where(hit.any(2), hit.argmax(2) - P, 0)


def undo(s, x, t, empty):
    n = np.arange(len(s))
    stack, depth, out = np.full((len(s), N + 1), empty, s.dtype), np.zeros(len(s), int), np.empty_like(s)
    for i in range(N):
        push = s[:, i] < t
        depth = np.where(push, depth + 1, np.maximum(depth - 1, 0))
        stack[n[push], depth[push]] = s[push, i]
        out[:, i] = stack[n, depth]
    return out


def trapped_water(s, x):
    return np.minimum(np.maximum.accumulate(s, 1), np.maximum.accumulate(s[:, ::-1], 1)[:, ::-1]) - s


def restarting_sum(s, x):
    return _scan(s, lambda c, v: np.where(c + v > 9, v, c + v))


def reverse_large(s, x, t):
    big = s >= t
    slots = np.argsort(~big, 1, kind="stable")                      # places of the large values, in order, first
    k = big.cumsum(1) - 1
    source = _take(slots, np.where(big, big.sum(1)[:, None] - 1 - k, 0))
    return np.where(big, _take(s, source), s)


def write_twice(s, x, v):
    n, out, at = np.arange(len(s)), np.zeros((len(s), 2 * N), s.dtype), np.zeros(len(s), int)
    for i in range(N):
        out[n, at] = s[:, i]
        out[n, at + 1] = s[:, i]                                    # overwritten next unless the value is doubled
        at = at + 1 + (s[:, i] == v)
    return out[:, :N]


def group_total(s, x):
    return ((x[:, :, None] == x[:, None, :]) * s[:, None, :]).sum(2) % 10


def pair_count(s, x):
    out = np.zeros_like(s)
    pair = s[:, :-1] * V + s[:, 1:]
    out[:, 1:] = (pair[:, :, None] == pair[:, None, :]).sum(2)
    return out


def same_parity_extreme(s, x, which):
    a, b = _pairs(s)
    same = a % 2 == b % 2
    return np.where(same, b, -1).max(2) if which == "largest" else np.where(same, b, 99).min(2)


def start_at_extreme(s, x, which):
    at = s.argmin(1) if which == "smallest" else s.argmax(1)
    return _take(s, (P + at[:, None]) % N)


def sort_interleaved(s, x, how):
    out = np.empty_like(s)
    out[:, ::2] = np.sort(s[:, ::2], 1)
    odd = np.sort(s[:, 1::2], 1)
    out[:, 1::2] = odd if how == "both up" else odd[:, ::-1]
    return out


def other_half_count(s, x):
    a, b = _pairs(s)
    return ((a == b) & ((I < 4) != (J < 4))).sum(2)


def reflect(s, x):
    return s.max(1, keepdims=True) + s.min(1, keepdims=True) - s


def low_high_order(s, x):
    return np.sort(s, 1)[:, [0, 7, 1, 6, 2, 5, 3, 4]]


# ---------- registry: name -> (function, sentence, parameter drawer) ----------
def _int(lo, hi):
    return lambda r: int(r.integers(lo, hi + 1))


def _one(*options):
    return lambda r: options[int(r.integers(len(options)))]


_FILL = _int(0, 9)
_TABLE = {
    "running total": (running_total, "Sum of all values up to here (or from here on), modulo m.", _int(5, 10), _one("before", "after")),
    "local mean": (local_mean, "Average, rounded down, of the existing values within r positions, own included.", _int(1, 2)),
    "median of three": (median_three, "Median of the left neighbour, the own value and the right neighbour; the two ends keep their value."),
    "distinct so far": (distinct_so_far, "Number of different values seen up to and including here."),
    "gap since same": (gap_since_same, "Distance back to the previous occurrence of the own value, 0 if there is none."),
    "what followed": (what_followed, "The value that came right after the previous occurrence of the own value; own value if there is none."),
    "run length": (run_length, "Length of the run of equal adjacent values this position belongs to."),
    "delete parity": (delete_parity, "Delete all even (0) or odd (1) values, close the gaps to the left, pad the end with a fixed value.", _int(0, 1), _FILL),
    "partition": (partition, "Move values of at least t to the front (or to the back), keeping the order inside both groups.", _int(3, 7), _one("large first", "small first")),
    "first copies": (first_copies, "Keep only the first copy of every value, close the gaps to the left, pad the end with a fixed value.", _FILL),
    "most common": (most_common, "Every position gets the most common value; ties go to the smallest (or largest) value.", _one("smallest", "largest")),
    "first unique": (first_unique, "Every position gets the first value that occurs exactly once, or a default if there is none.", _FILL),
    "reverse blocks": (reverse_blocks, "Cut the sequence into blocks of k (the last may be shorter) and reverse each block.", _int(2, 4)),
    "shuffle": (shuffle, "Riffle the two halves together (interleave), or list the even positions then the odd ones (deinterleave).", _one("interleave", "deinterleave")),
    "pointer": (pointer, "Use the own value, modulo 8, as the position to read from."),
    "rotate by value": (rotate_by_value, "Rotate the sequence to the left by the value found at position p.", _int(0, 7)),
    "first place": (first_place, "Position at which the own value first occurs."),
    "dense rank": (dense_rank, "Number of different values in the sequence that are smaller than the own value."),
    "records": (records, "Keep a value only if it is strictly higher (or lower) than everything before it, else write a fixed value.", _one("high", "low"), _FILL),
    "peaks": (peaks, "Keep a value only if it is strictly larger than its existing neighbours, else write a fixed value.", _FILL),
    "moves so far": (moves_so_far, "Number of upward (or downward) steps between adjacent values up to here.", _one("up", "down")),
    "hold large": (hold_large, "The latest value of at least t up to and including here; own value if there is none yet.", _int(4, 7)),
    "since reset": (since_reset, "Counter that goes up by one per position from 1 and is set to 0 by every value of at most t.", _int(0, 3)),
    "segment max": (segment_max, "Values of at most t are separators and stay; every other position gets the maximum of its segment.", _int(1, 3)),
    "reverse segments": (reverse_segments, "Values of at least t are separators and stay; the stretches between them are each reversed.", _int(6, 8)),
    "nesting depth": (nesting_depth, "Bracket depth after this position: values up to a open, values from b close, never below 0.", _int(2, 4), _int(6, 8)),
    "toggle": (toggle, "Every value of at least t flips a switch that starts off; positions with the switch on keep their value, others get a fixed value.", _int(4, 7), _FILL),
    "blank repeats": (blank_repeats, "Replace a value that already occurred earlier by a fixed value.", _FILL),
    "swap extremes": (swap_extremes, "Every maximum becomes the minimum and every minimum becomes the maximum; other values stay."),
    "sum of larger": (sum_of_larger, "Sum, modulo 10, of all values in the sequence larger than the own value."),
    "has partner": (has_partner, "Keep a value only if some other position completes it to a given total, else write a fixed value.", _int(6, 12), _FILL),
    "closest value": (closest_value, "The different value in the sequence that is numerically closest to the own value, the smaller on ties; own value if all are equal."),
    "distance to value": (distance_to, "Distance to the nearest occurrence of value v, 9 if it does not occur.", _int(0, 9)),
    "times number": (times_number, "Read the sequence as an 8-digit decimal number, multiply by m, keep the last 8 digits.", _int(2, 6)),
    "bubble pass": (bubble_pass, "One left-to-right bubble sort pass: each adjacent pair in turn is swapped if it is out of order."),
    "step toward": (step_toward, "Move the own value by one toward the left (or right) neighbour's value; a position without that neighbour stays.", _one("left", "right")),
    "leaky counter": (leaky_counter, "Counter from 0 that goes up at values of at least t and down at others, never below 0.", _int(3, 6)),
    "reverse if": (reverse_if, "Reverse the whole sequence if the value at position p is at least t, else leave it.", _int(0, 7), _int(3, 7)),
    "longest run value": (longest_run_value, "Every position gets the value of the longest run of equal adjacent values, the earliest on ties."),
    "span of value": (span_of_value, "Distance between the first and the last occurrence of the own value."),
    "range so far": (range_so_far, "Maximum minus minimum of the values up to and including here."),
    "frequency sort": (frequency_sort, "Sort by how often a value occurs, commonest first, ties by smaller value."),
    "direction": (direction, "2 if the value rose from the previous position, 1 if unchanged (or first), 0 if it fell."),
    "climb length": (climb_length, "Length of the non-decreasing stretch that ends here."),
    "fill missing": (fill_missing, "Values below t are missing and become the rounded-down average of the nearest present value on each side (or the one side that exists); if all are missing nothing changes.", _int(2, 5)),
    "visible left": (visible_left, "Looking left over a skyline: number of earlier values larger than everything between them and here."),
    "wait for larger": (wait_for_larger, "Number of positions until the next larger value, 0 if none follows."),
    "undo": (undo, "Values below t are pushed on a stack, values of at least t pop one; output the top after this position, a fixed value if empty.", _int(5, 8), _FILL),
    "trapped water": (trapped_water, "Depth of rain water standing here if the values are wall heights."),
    "restarting sum": (restarting_sum, "Running sum that starts over with the own value whenever it would exceed 9."),
    "reverse large": (reverse_large, "The values of at least t are reversed among their own places; the other values stay.", _int(2, 6)),
    "write twice": (write_twice, "Write every occurrence of value v twice, pushing the rest right; what passes the end is lost.", _int(0, 9)),
    "group total": (group_total, "Sum, modulo 10, of the stream over all positions whose original token equals the token here."),
    "pair count": (pair_count, "How often the pair (left neighbour, own value) occurs as an adjacent pair in the sequence; 0 at the first position."),
    "same parity extreme": (same_parity_extreme, "Largest (or smallest) value in the sequence with the same parity as the own value.", _one("largest", "smallest")),
    "start at extreme": (start_at_extreme, "Rotate the sequence so that its first smallest (or largest) value comes first.", _one("smallest", "largest")),
    "sort interleaved": (sort_interleaved, "Sort the even positions upward among themselves, and the odd positions upward (or downward) among themselves.", _one("both up", "odd down")),
    "other half count": (other_half_count, "How often the own value occurs in the other half of the sequence."),
    "reflect": (reflect, "Mirror the value inside the range of the sequence: maximum plus minimum minus own value."),
    "low high order": (low_high_order, "Reorder as smallest, largest, second smallest, second largest, and so on."),
}
_TABLE = {"practice " + k: v for k, v in _TABLE.items()}
KINDS = {k: v[1] for k, v in _TABLE.items()}


def draw(name, rng):
    return (name, *(d(rng) for d in _TABLE[name][2:]))


def apply(op, s, x):
    s, x = np.array(s, dtype=np.int64), np.array(x, dtype=np.int64)     # copies: the inputs are never changed
    return np.asarray(_TABLE[op[0]][0](s, x, *op[1:]), dtype=np.int64)
