"""Sixty invented list functions: input 8 values 0..9; the output list is cut to 8 values, filled with 0, last digits kept."""
import numpy as np

L = 8
P = np.arange(L)


def finish(v):
    """Cut or fill to 8 columns, absolute value, last digit."""
    v = np.asarray(v, dtype=np.int64)[:, :L]
    if v.shape[1] < L:
        v = np.concatenate([v, np.zeros((len(v), L - v.shape[1]), np.int64)], 1)
    return np.abs(v) % 10


def pack(v, keep):
    """The kept entries of each row, in order, closed up to the left, zeros behind."""
    v = np.broadcast_to(v, keep.shape)
    order = np.argsort(~keep, axis=1, kind="stable")
    return finish(np.where(np.take_along_axis(keep, order, 1), np.take_along_axis(v, order, 1), 0))


def by(s, key):
    """Rows reordered by ascending key, ties in list order."""
    return np.take_along_axis(s, np.argsort(key, axis=1, kind="stable"), 1)


def cat(*parts):
    return np.concatenate(parts, 1)


def pairs(a, b):
    """a1 b1 a2 b2 ..."""
    return np.stack([a, b], 2).reshape(len(a), -1)


def before(s):
    """Whether each element occurred earlier in the list."""
    return ((s[:, None, :] == s[:, :, None]) & (P[None, :] < P[:, None])).any(2)


def counts(s):
    return (s[:, None, :] == s[:, :, None]).sum(2)


def starts(s):
    """Whether a run of equal neighbours starts here."""
    return cat(np.ones((len(s), 1), bool), s[:, 1:] != s[:, :-1])


def run_length(s):
    """At the start of each run its length (elsewhere the length of what is left of the run)."""
    r = np.ones_like(s)
    for i in range(L - 2, -1, -1):
        r[:, i] = np.where(s[:, i] == s[:, i + 1], r[:, i + 1] + 1, 1)
    return r


def f_drop_smallest(s): return pack(s, s != s.min(1, keepdims=True))
def f_climbers(s): return pack(s, cat(np.zeros((len(s), 1), bool), s[:, 1:] > s[:, :-1]))
def f_echo_odd(s): return pack(pairs(s, s), pairs(np.ones_like(s), s % 2) == 1)
def f_turn_rest(s): return finish(np.take_along_axis(s[:, 1:], (P[:7] + s[:, :1]) % 7, 1))
def f_kinds_so_far(s): return finish((~before(s)).cumsum(1))
def f_span_front(s): return finish(cat(s.max(1, keepdims=True) + s.min(1, keepdims=True), s))


def f_largest_swap(s):
    o, r, i = s.copy(), np.arange(len(s)), s.argmax(1)
    o[r, i] = s[:, 0]
    o[:, 0] = s[r, i]
    return finish(o)


def f_after_even(s, v): return pack(pairs(s, np.full_like(s, v)), pairs(np.ones_like(s), 1 - s % 2) == 1)
def f_even_first(s): return finish(by(s, s % 2))


def f_sort_alternate(s):
    o = s.copy()
    o[:, 1::2] = np.sort(s[:, 1::2], 1)
    return finish(o)


def f_mirror_sums(s): return finish(s[:, :4] + s[:, :3:-1])
def f_even_total_reverse(s): return finish(np.where(s.sum(1, keepdims=True) % 2 == 0, s[:, ::-1], s))
def f_merge_runs(s): return pack(s, starts(s))
def f_run_lengths(s): return pack(run_length(s), starts(s))
def f_tally(s): return pack(pairs(s, counts(s)), np.repeat(~before(s), 2, 1))


def f_pointers(s):
    ok = (s >= 1) & (s <= L)
    return pack(np.take_along_axis(s, np.clip(s - 1, 0, L - 1), 1), ok)


def f_last_to_first(s): return finish(np.where(s == s[:, -1:], s[:, :1], s))
def f_cut_by_odd(s): return pack(s, P >= (s % 2).sum(1, keepdims=True))
def f_times_next(s): return finish(cat(s[:, :-1] * s[:, 1:], s[:, -1:]))
def f_less_smallest(s): return finish(s - s.min(1, keepdims=True))
def f_where_above(s, t): return pack(P[None] + 1, s > t)
def f_singles(s): return pack(s, counts(s) == 1)
def f_riffle(s): return finish(pairs(s[:, :4], s[:, 4:]))
def f_neighbour_swap(s): return finish(s[:, P ^ 1])
def f_heavier_half(s): return finish(np.where((s[:, :4].sum(1) >= s[:, 4:].sum(1))[:, None], s[:, :4], s[:, 4:]))


def f_second_times(s):
    return pack(cat(np.repeat(s[:, 1:2], 9, 1), s[:, 2:]), cat(np.arange(9) < s[:, :1], np.ones((len(s), 6), bool)))


def f_after_largest(s): return pack(s, P > s.argmax(1)[:, None])


def f_until_repeat(s):
    b = before(s)
    return pack(s, b.cumsum(1) - b == 0)


def f_distinct_down(s):
    d = -np.sort(-s, 1)
    return pack(d, starts(d))


def f_countdown(s):
    return pack(cat(np.broadcast_to(np.arange(9, 0, -1), (len(s), 9)), s[:, 1:]),
                cat(np.arange(9, 0, -1) <= s[:, :1], np.ones((len(s), 7), bool)))


def f_times_first(s): return finish(s * s[:, :1])


def f_between_extremes(s):
    a, b = s.argmin(1)[:, None], s.argmax(1)[:, None]
    return pack(s, (P > np.minimum(a, b)) & (P < np.maximum(a, b)))


def f_toggle(s, v):
    return np.where((s == v).any(1)[:, None], pack(s, s != v), finish(cat(np.full((len(s), 1), v), s)))


def f_flatten_peaks(s):
    o = s.copy()
    o[:, 1:-1][(s[:, 1:-1] > s[:, :-2]) & (s[:, 1:-1] > s[:, 2:])] = 0
    return finish(o)


def f_gap_to_last(s): return finish(s - s[:, -1:])


def f_restart_total(s):
    o = s.copy()
    for i in range(1, L):
        o[:, i] += np.where(s[:, i] % 2 == 1, o[:, i - 1], 0)
    return finish(o)


def f_longest_run(s):
    r = run_length(s)
    i = r.argmax(1)[:, None]
    return finish(np.where(P < np.take_along_axis(r, i, 1), np.take_along_axis(s, i, 1), 0))


def f_smallest_leads(s): return finish(np.take_along_axis(s, (P + s.argmin(1)[:, None]) % L, 1))
def f_alternate_first(s): return finish(cat(s[:, 1::2], s[:, ::2]))


def f_parity_wall(s):
    wall = cat(s[:, :-1] % 2 != s[:, 1:] % 2, np.zeros((len(s), 1), bool))
    return pack(pairs(s, np.zeros_like(s)), pairs(np.ones_like(wall), wall))


def f_multiples(s):
    f = s[:, :1]
    return pack(s, np.where(f == 0, s == 0, s % np.maximum(f, 1) == 0))


def f_delete_ahead(s): return pack(s, (P > 0) & (P != s[:, :1]))


def f_reverse_some(s):
    n = np.minimum(s[:, :1], 7)
    q = P[:7]
    return finish(np.take_along_axis(s[:, 1:], np.where(q < n, n - 1 - q, q), 1))


def f_compare_first(s):
    r, f = s[:, 1:], s[:, :1]
    return finish(np.stack([(r > f).sum(1), (r == f).sum(1), (r < f).sum(1)], 1))


def f_above_average(s): return pack(s, s * L > s.sum(1, keepdims=True))
def f_there_and_back(s): return finish(cat(s[:, :4], s[:, 3::-1]))
def f_common_first(s): return finish(by(s, -counts(s)))


def f_sort_by_ends(s):
    u = np.sort(s, 1)
    return finish(np.where(s[:, :1] < s[:, -1:], u, u[:, ::-1]))


def f_odd_copies_even(s):
    o = s.copy()
    last = np.full(len(s), -1)
    for i in range(L):
        last = np.where(s[:, i] % 2 == 0, s[:, i], last)
        o[:, i] = np.where(last >= 0, last, s[:, i])
    return finish(o)


def f_wait_for(s, t): return pack(s, (s > t).cumsum(1) > 0)
def f_split_even(s): return pack(pairs(np.where(s % 2 == 0, s // 2, s), s // 2), pairs(np.ones_like(s), 1 - s % 2) == 1)


def f_around_first(s):
    return finish(by(s, np.where(P == 0, 1, np.where(s < s[:, :1], 0, 2))))


def f_prefix_total(s, k): return finish(cat(s[:, :k], s[:, :k].sum(1, keepdims=True)))


def f_missing(s):
    d = np.arange(10)
    return pack(d[None], ~(s[:, :, None] == d).any(1))


def f_high_low(s):
    u = np.sort(s, 1)
    return finish(pairs(u[:, :3:-1], u[:, :4]))


def f_remove_twins(s):
    e = s[:, 1:] == s[:, :-1]
    i = np.where(e.any(1), e.argmax(1), 99)[:, None]
    return pack(s, (P != i) & (P != i + 1))


def f_tail_front(s, k): return finish(cat(s[:, L - k:] + 1, s[:, :L - k]))
def f_pair_winners(s): return finish(np.maximum(s[:, ::2], s[:, 1::2]))


def f_majority(s):
    c = counts(s)
    i = c.argmax(1)[:, None]
    return finish(np.where(np.take_along_axis(c, i, 1) >= 3, np.take_along_axis(s, i, 1), s))


def f_records(s): return pack(s, starts(np.maximum.accumulate(s, 1)))


digit = lambda lo, hi: (lambda rng: (int(rng.integers(lo, hi + 1)),))
TABLE = {  # name: (function, sentence, parameter draw or None)
    "drop smallest": (f_drop_smallest, "Remove every copy of the smallest number.", None),
    "climbers": (f_climbers, "Keep only the numbers that are larger than the number just before them.", None),
    "echo odd": (f_echo_odd, "Write every odd number twice.", None),
    "turn rest": (f_turn_rest, "Take off the first number N and rotate the rest N steps to the left.", None),
    "kinds so far": (f_kinds_so_far, "Replace each number by how many different numbers have appeared up to and including it.", None),
    "span front": (f_span_front, "Put the sum of the largest and the smallest number in front of the list.", None),
    "largest swap": (f_largest_swap, "Swap the first number with the (first) largest number.", None),
    "after even": (f_after_even, "Insert the fixed number V after every even number.", digit(1, 9)),
    "even first": (f_even_first, "List the even numbers first and then the odd numbers, each in their original order.", None),
    "sort alternate": (f_sort_alternate, "Sort the numbers in places 2, 4, 6 and 8 among themselves and leave the others where they are.", None),
    "mirror sums": (f_mirror_sums, "Add the first number to the last, the second to the second-last, and so on, giving four sums.", None),
    "even total reverse": (f_even_total_reverse, "Reverse the list if its total is even, otherwise leave it alone.", None),
    "merge runs": (f_merge_runs, "Shrink every run of equal neighbours to a single number.", None),
    "run lengths": (f_run_lengths, "Give the length of each run of equal neighbours.", None),
    "tally": (f_tally, "For each different number, in order of first appearance, write the number and how often it occurs.", None),
    "pointers": (f_pointers, "Read each number as a place in the list and write what stands there, skipping numbers that are not a place from 1 to 8.", None),
    "last to first": (f_last_to_first, "Replace every number equal to the last number by the first number.", None),
    "cut by odd": (f_cut_by_odd, "Remove as many numbers from the start as there are odd numbers in the list.", None),
    "times next": (f_times_next, "Multiply each number by the one after it and leave the last number as it is.", None),
    "less smallest": (f_less_smallest, "Subtract the smallest number from every number.", None),
    "where above": (f_where_above, "Give the places, counted from 1, of the numbers larger than T.", digit(2, 7)),
    "singles": (f_singles, "Keep only the numbers that occur exactly once.", None),
    "riffle": (f_riffle, "Interleave the first half of the list with the second half.", None),
    "neighbour swap": (f_neighbour_swap, "Swap the numbers within each pair: first with second, third with fourth, and so on.", None),
    "heavier half": (f_heavier_half, "Give only the half of the list with the larger total, the first half if they are equal.", None),
    "second times": (f_second_times, "Write the second number as many times as the first number says, followed by the rest of the list.", None),
    "after largest": (f_after_largest, "Give everything that comes after the first largest number.", None),
    "until repeat": (f_until_repeat, "Stop the list right after the first number that has been seen before.", None),
    "distinct down": (f_distinct_down, "List the different numbers from largest to smallest.", None),
    "countdown": (f_countdown, "Replace the first number by a countdown from it to 1.", None),
    "times first": (f_times_first, "Multiply every number by the first number.", None),
    "between extremes": (f_between_extremes, "Give the numbers standing strictly between the first smallest and the first largest number.", None),
    "toggle": (f_toggle, "If V is in the list remove every V, otherwise put V in front.", digit(1, 9)),
    "flatten peaks": (f_flatten_peaks, "Replace by 0 every number that is larger than both of its neighbours.", None),
    "gap to last": (f_gap_to_last, "Replace each number by its distance from the last number.", None),
    "restart total": (f_restart_total, "Give the running total, starting afresh at every even number.", None),
    "longest run": (f_longest_run, "Give only the longest run of equal neighbours, the earliest one if there are several.", None),
    "smallest leads": (f_smallest_leads, "Rotate the list so that the first smallest number comes first.", None),
    "alternate first": (f_alternate_first, "List the numbers in places 2, 4, 6 and 8 and then those in places 1, 3, 5 and 7.", None),
    "parity wall": (f_parity_wall, "Insert a 0 between neighbours when one is even and the other odd.", None),
    "multiples": (f_multiples, "Keep only the multiples of the first number.", None),
    "delete ahead": (f_delete_ahead, "Take off the first number N and also delete the number N places after it, if there is one.", None),
    "reverse some": (f_reverse_some, "Take off the first number N and reverse the next N numbers.", None),
    "compare first": (f_compare_first, "Count how many of the later numbers are larger than, equal to and smaller than the first number.", None),
    "above average": (f_above_average, "Keep only the numbers above the average of the list.", None),
    "there and back": (f_there_and_back, "Give the first four numbers and then the same four backwards.", None),
    "common first": (f_common_first, "Order the numbers by how often they occur, most frequent first, ties in original order.", None),
    "sort by ends": (f_sort_by_ends, "Sort upwards if the first number is smaller than the last, otherwise sort downwards.", None),
    "odd copies even": (f_odd_copies_even, "Replace each odd number by the nearest even number before it, if there is one.", None),
    "wait for": (f_wait_for, "Drop everything before the first number larger than T.", digit(4, 8)),
    "split even": (f_split_even, "Replace each even number by its two halves.", None),
    "around first": (f_around_first, "Move all numbers smaller than the first number in front of it, keeping the order otherwise.", None),
    "prefix total": (f_prefix_total, "Give the first K numbers followed by their total.", digit(3, 6)),
    "missing": (f_missing, "List in increasing order the digits 0 to 9 that are not in the list.", None),
    "high low": (f_high_low, "Give the largest, the smallest, the second largest, the second smallest, and so on.", None),
    "remove twins": (f_remove_twins, "Remove the first two neighbours that are equal to each other.", None),
    "tail front": (f_tail_front, "Move the last K numbers to the front and add 1 to each of them.", digit(2, 5)),
    "pair winners": (f_pair_winners, "From each pair (first and second, third and fourth, and so on) give the larger number.", None),
    "majority": (f_majority, "If some number occurs three times or more, turn the whole list into the most frequent one (earliest on ties), otherwise leave it alone.", None),
    "records": (f_records, "Keep only the first number and every later number larger than all before it.", None),
}
KINDS = {"practice " + name: sentence for name, (_, sentence, _) in TABLE.items()}


def draw(name, rng):
    parameters = TABLE[name.removeprefix("practice ")][2]
    return (name,) + (parameters(rng) if parameters else ())


def apply(op, s, x=None):
    return TABLE[op[0].removeprefix("practice ")][0](np.array(s, dtype=np.int64), *op[1:])
