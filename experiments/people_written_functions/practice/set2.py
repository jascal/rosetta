"""Sixty small list exercises over 8 values 0..9.

Each is evaluated over ordinary integers; the output list is then cut to 8 values, filled with 0 at the end,
and each value is replaced by the last decimal digit of its absolute value. In the descriptions k is the parameter.
"""
import numpy as np

LENGTH = 8
P = np.arange(LENGTH)
KINDS, RULES, OPTIONS = {}, {}, {}


def rule(name, text, *options):
    """Register a function; options holds one tuple of possible values for each parameter."""
    def add(f):
        name_ = "practice " + name
        assert name_ not in KINDS
        KINDS[name_], RULES[name_], OPTIONS[name_] = text, f, options
        return f
    return add


def repeat(v, counts):
    """Each row's values, each written counts times in order, cut or filled with 0 to 8 places."""
    ends = np.cumsum(counts, 1)
    q = (ends[:, None, :] <= P[None, :, None]).sum(2)
    return np.where(q < v.shape[1], np.take_along_axis(v, np.minimum(q, v.shape[1] - 1), 1), 0)


def keep(v, mask):
    return repeat(np.broadcast_to(v, mask.shape), mask.astype(np.int64))


def column(*v):
    return np.stack(v, 1)


def equal(s):
    return s[:, :, None] == s[:, None, :]                                   # [row, place, other place]


def new(s):
    """True where the value has not occurred earlier."""
    return ~(equal(s) & (P[None, :] < P[:, None])).any(2)


def starts(s):
    """True where a run of equal numbers starts."""
    return np.concatenate([np.ones((len(s), 1), bool), s[:, 1:] != s[:, :-1]], 1)


def order(s, key):
    return np.take_along_axis(s, np.argsort(key, 1, kind="stable"), 1)


def parity(s, which):
    return s % 2 == (which == "odd")


def draw(name, rng):
    picked = [o[int(rng.integers(len(o)))] for o in OPTIONS[name]]
    return (name, *picked)


def apply(op, s, x=None):
    s = np.array(s, dtype=np.int64)
    v = np.abs(np.asarray(RULES[op[0]](s, *op[1:]), dtype=np.int64))[:, :LENGTH] % 10
    out = np.zeros((len(s), LENGTH), np.int64)
    out[:, :v.shape[1]] = v
    return out


SIDES = ("even", "odd")

rule("keep parity", "Keep only the even (or only the odd) numbers.", SIDES)(lambda s, w: keep(s, parity(s, w)))
rule("keep above", "Keep only the numbers greater than k.", (2, 3, 4, 5, 6))(lambda s, k: keep(s, s > k))
rule("reverse", "Reverse the list.")(lambda s: s[:, ::-1])
rule("running total", "Replace each number by the total of the list up to and including it.")(lambda s: s.cumsum(1))
rule("steps", "List the differences from each number to the next.")(lambda s: s[:, 1:] - s[:, :-1])
rule("distinct sorted", "List the different numbers that occur, from small to large.")(
    lambda s: (lambda t: keep(t, starts(t)))(np.sort(s, 1)))
rule("first occurrences", "Remove every number that has already occurred earlier in the list.")(lambda s: keep(s, new(s)))
rule("stutter", "Write every number twice in a row.")(lambda s: np.repeat(s, 2, 1))
rule("swap pairs", "Swap the two numbers in each pair of neighbours.")(lambda s: s[:, P ^ 1])
rule("drop front", "Drop the first k numbers.", (1, 2, 3, 4))(lambda s, k: s[:, k:])
rule("last backwards", "List the last k numbers, starting from the end.", (3, 4, 5))(lambda s, k: s[:, ::-1][:, :k])
rule("every other", "Take every second number, starting with the first.")(lambda s: s[:, ::2])
rule("record so far", "Replace each number by the largest number seen up to that point.")(
    lambda s: np.maximum.accumulate(s, 1))
rule("add first", "Add the first number to every number.")(lambda s: s + s[:, :1])
rule("below largest", "Replace each number by how far it is below the largest number.")(
    lambda s: s.max(1, keepdims=True) - s)


@rule("run lengths", "List the lengths of the runs of equal neighbours.")
def _(s):
    b = starts(s)
    run = b.cumsum(1)
    return (run[:, None, :] == P[None, :, None] + 1).sum(2)


rule("collapse runs", "Shorten every run of equal neighbours to a single number.")(lambda s: keep(s, starts(s)))
rule("parity groups", "Put the even numbers before the odd numbers, keeping the order within each group.")(
    lambda s: order(s, s % 2))
rule("smallest and largest", "Return the smallest number followed by the largest number.")(
    lambda s: column(s.min(1), s.max(1)))
rule("total", "Return only the sum of the list.")(lambda s: s.sum(1, keepdims=True))
rule("how often", "Replace each number by how many times it occurs in the list.")(lambda s: equal(s).sum(2))
rule("separator", "Put the number k between every two neighbours.", tuple(range(10)))(
    lambda s, k: np.stack([s, np.full_like(s, k)], 2).reshape(len(s), -1))
rule("copies of itself", "Write each number as many times as its own value.")(lambda s: repeat(s, s))
rule("places above", "List the places, counted from 1, of the numbers greater than k.", (3, 4, 5, 6))(
    lambda s, k: keep(P + 1, s > k))
rule("front while small", "Take numbers from the front as long as they are less than k.", (6, 7, 8, 9))(
    lambda s, k: keep(s, np.logical_and.accumulate(s < k, 1)))
rule("after first parity", "Return what comes after the first even (or odd) number.", SIDES)(
    lambda s, w: keep(s, (parity(s, w).cumsum(1) - parity(s, w)) > 0))
rule("pair sums", "Cut the list into pairs and return the sum of each pair.")(lambda s: s[:, ::2] + s[:, 1::2])
rule("shuffle halves", "Take numbers in turn from the first half and the second half.")(
    lambda s: s[:, [0, 4, 1, 5, 2, 6, 3, 7]])
rule("above average", "Keep only the numbers greater than the average of the list.")(
    lambda s: keep(s, s * LENGTH > s.sum(1, keepdims=True)))
rule("top few", "List the k largest numbers, from large to small.", (3, 4, 5))(lambda s, k: np.sort(s, 1)[:, ::-1][:, :k])
rule("without largest", "Remove every copy of the largest number.")(lambda s: keep(s, s < s.max(1, keepdims=True)))
rule("loners", "Keep only the numbers that occur exactly once.")(lambda s: keep(s, equal(s).sum(2) == 1))
rule("first to back", "Move the first number to the end.")(lambda s: np.roll(s, -1, 1))
rule("countdown", "Count down from the first number to 0.")(lambda s: np.maximum(s[:, :1] - P, 0))
rule("peaks", "List the numbers that are greater than both of their neighbours, leaving out the two ends.")(
    lambda s: keep(s[:, 1:-1], (s[:, 1:-1] > s[:, :-2]) & (s[:, 1:-1] > s[:, 2:])))
rule("climbers", "Keep only the numbers that are greater than the number just before them.")(
    lambda s: keep(s[:, 1:], s[:, 1:] > s[:, :-1]))
rule("times last", "Multiply every number by the last number.")(lambda s: s * s[:, -1:])
rule("neighbour products", "List the product of each number and the next one.")(lambda s: s[:, 1:] * s[:, :-1])
rule("mirror half", "Take the first half and follow it by its reverse.")(lambda s: s[:, [0, 1, 2, 3, 3, 2, 1, 0]])
rule("how many smaller", "Replace each number by how many numbers in the list are smaller than it.")(
    lambda s: (s[:, None, :] < s[:, :, None]).sum(2))
rule("total in front", "Put the sum of the list in front of the list.")(
    lambda s: np.concatenate([s.sum(1, keepdims=True), s], 1))
rule("copy over odd", "Replace each odd number by the original number just before it, leaving the first number alone.")(
    lambda s: np.where((s % 2 == 1) & (P > 0), np.roll(s, 1, 1), s))
rule("sort half", "Sort the first half from small to large and leave the second half alone.")(
    lambda s: np.concatenate([np.sort(s[:, :4], 1), s[:, 4:]], 1))
rule("split by first", "Put the numbers smaller than the first number in front of all the others, keeping the order otherwise.")(
    lambda s: order(s, s >= s[:, :1]))
rule("first says how many", "Let the first number say how many of the numbers after it to return.")(
    lambda s: keep(s[:, 1:], P[:-1] < s[:, :1]))
rule("total after", "Replace each number by the sum of all the numbers after it.")(
    lambda s: s.sum(1, keepdims=True) - s.cumsum(1))
rule("parity tally", "Replace each number by how many even (or odd) numbers there are up to and including it.", SIDES)(
    lambda s, w: parity(s, w).cumsum(1))
rule("swap ends", "Swap the first and the last number.")(lambda s: s[:, [7, 1, 2, 3, 4, 5, 6, 0]])
rule("rising start", "Take numbers from the front as long as each is greater than the one before it.")(
    lambda s: keep(s, np.logical_and.accumulate(np.concatenate([np.ones((len(s), 1), bool), s[:, 1:] > s[:, :-1]], 1), 1)))
rule("opposite gaps", "Pair the first number with the last, the second with the second to last and so on, and list how far apart they are.")(
    lambda s: np.abs(s - s[:, ::-1])[:, :4])


@rule("favourite", "Return all copies of the most frequent number, taking the one that occurs first if there is a tie.")
def _(s):
    best = np.take_along_axis(s, equal(s).sum(2).argmax(1)[:, None], 1)
    return keep(s, s == best)


rule("absent digits", "List the digits from 0 to 9 that do not occur in the list.")(
    lambda s: keep(np.arange(10), ~(s[:, None, :] == np.arange(10)[None, :, None]).any(2)))
rule("parity totals", "Return the sum of the even numbers followed by the sum of the odd numbers.")(
    lambda s: column((s * (s % 2 == 0)).sum(1), (s * (s % 2)).sum(1)))
rule("reverse blocks", "Cut the list into blocks of k numbers and reverse each block, including a shorter last one.", (3, 4))(
    lambda s, k: s[:, [i for b in range(0, LENGTH, k) for i in reversed(range(b, min(b + k, LENGTH)))]])
rule("pair winners", "Cut the list into pairs and return the larger number of each pair.")(
    lambda s: np.maximum(s[:, ::2], s[:, 1::2]))
rule("window sums", "List the sum of every three numbers in a row.")(lambda s: s[:, :-2] + s[:, 1:-1] + s[:, 2:])
rule("perhaps reverse", "Reverse the list if the first number is greater than the last, and otherwise leave it alone.")(
    lambda s: np.where(s[:, :1] > s[:, -1:], s[:, ::-1], s))
rule("delete one smallest", "Delete the first copy of the smallest number.")(
    lambda s: keep(s, P != s.argmin(1)[:, None]))
rule("bump repeats", "Add 1 to every number that has already occurred earlier in the list.")(lambda s: s + ~new(s))
rule("nearest to target", "Sort the numbers by how far they are from k, nearest first, keeping the order of ties.", (3, 4, 5, 6))(
    lambda s, k: order(s, np.abs(s - k)))
