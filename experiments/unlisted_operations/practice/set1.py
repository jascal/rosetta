"""Practice set: 60 kinds of sequence operation on [sequences, 8] streams of values 0..9. Development material, not blind.

KINDS: name -> one-sentence description.  PARAMETERS: name -> options for each random parameter.
draw(name, rng) -> (name, parameter...).  apply(op, s, x) -> new int64 array.  No kind uses x.
Positions are numbered 0..7 from the left; "within r" windows are cut off at the ends unless the description says circular.
"""
import numpy as np

N, V = 8, 10
P = np.arange(N)
SIDES = ("before", "after")
SPEC = {
    # totals and averages
    "running total": ("The sum modulo m of the own token and all tokens before (or after) it.", range(5, 11), SIDES),
    "circular window total": ("The sum modulo 10 of the own token and the next w-1 tokens, wrapping around the end.", range(2, 5)),
    "restarting total": ("The running sum modulo 10 from the left, started afresh at every token that is at most r.", range(1, 4)),
    "total of larger": ("The sum modulo 10 of all tokens that are larger (or smaller) than the own token.", ("larger", "smaller")),
    "window mean": ("The mean, rounded down, of the tokens within r positions.", (1, 2)),
    "window median": ("The lower median of the tokens within r positions.", (1, 2)),
    "window range": ("The largest minus the smallest token within r positions.", (1, 2)),
    "decaying average": ("Scanning from the left (or right), each answer is the mean, rounded down, of the previous answer and the token; the first answer is the first token.", ("left", "right")),
    "balance": ("The absolute difference between the sum of the tokens before and the sum of those after, capped at 9.",),
    "block summary": ("Cut the sequence into blocks of b and give every position its block's max, min or sum modulo 10.", (2, 4), ("max", "min", "sum")),
    "budget": ("Tokens pass from the left while the running sum including them is at most t; the rest become 0.", range(10, 26)),
    # repeats, sets and frequencies
    "distinct so far": ("The number of different values among the own token and all those before (or after) it.", SIDES),
    "first occurrence": ("The position at which the own value first (or last) occurs in the sequence.", ("first", "last")),
    "distance to repeat": ("The distance to the closest equal token before (or after), or 0 if there is none.", SIDES),
    "what followed last time": ("The token right after the most recent earlier occurrence of the own value, or the own value if it is new.",),
    "most common": ("Every position gets the most (or least) common value present, ties going to the smaller (or larger) value.", ("most", "least"), ("smaller", "larger")),
    "appearance label": ("Number the different values 0, 1, 2, ... in order of first appearance and replace each token by its number.",),
    "histogram": ("Position i gets the number of tokens equal to i + b.", range(3)),
    "only unique": ("Keep tokens whose value occurs exactly once and replace the others by f.", range(V)),
    "similar tokens": ("The number of other tokens that differ from the own one by at most d.", range(1, 4)),
    "partner for sum": ("One plus the position of the first other token that adds up to t with the own token, or 0 if there is none.", range(5, 14)),
    "move to front code": ("Move-to-front coding: the index of the token in a list that starts as 0..9 and has every token moved to its front once read.",),
    "self overlap": ("Position i gets the number of tokens that equal the token i places further on, wrapping around the end.",),
    # runs and scans
    "run length": ("The length of the run of equal adjacent tokens that the position belongs to.",),
    "run number": ("The number of times the token changed from one position to the next up to the own position.",),
    "next different": ("The closest token after (or before) that differs from the own one, or the own one if there is none.", SIDES),
    "records so far": ("The number of tokens up to the own position that are strictly larger (or smaller) than everything before them.", ("larger", "smaller")),
    "span": ("The number of consecutive positions ending at the own one whose tokens are all at most (or at least) the own token.", ("at most", "at least")),
    "worst drop so far": ("The largest fall from any token to a later (or the same) one, both up to the own position.",),
    "nesting depth": ("The depth after reading the token, where tokens of at least c open a level and others close one, never going below 0.", range(3, 7)),
    "switch": ("Tokens of at least c flip an initially off switch and always pass; other tokens pass while it is on and become 0 while it is off.", range(5, 9)),
    "hold until change": ("Hold the first token and replace the held value by the current token whenever they differ by at least d; answer the held value.", range(2, 6)),
    "fill blanks": ("Tokens below c are blanks and take the closest non-blank token to the left (or right), staying as they are if there is none.", range(2, 7), ("left", "right")),
    # removing, reordering
    "delete by parity": ("Delete the even (or odd) tokens, close up to the left and fill the free end with f.", ("even", "odd"), range(V)),
    "remove duplicates": ("Keep only the first occurrence of each value, close up to the left and fill the free end with f.", range(V)),
    "partition": ("Move the tokens below c in front of (or behind) the others, keeping the order inside both groups.", range(2, 9), ("front", "behind")),
    "bubble pass": ("One left-to-right bubble sort pass: swap each adjacent pair in turn if the left token is larger (or smaller).", ("larger", "smaller")),
    "sort alternate positions": ("Sort the tokens at even (or odd) positions upwards among themselves and leave the others in place.", ("even", "odd")),
    "sort by frequency": ("Sort the tokens with the most common value first, ties by smaller value.",),
    "zigzag sort": ("Order the tokens smallest, largest, second smallest, second largest and so on (or starting with the largest).", ("smallest", "largest")),
    "sorted position": ("The position the token moves to when the sequence is sorted upwards (or downwards) with equal tokens keeping their order.", ("up", "down")),
    "reverse blocks": ("Cut the sequence into blocks of b (the last may be shorter) and reverse each block.", (2, 3, 4, 5)),
    "reverse beginning": ("Reverse the part from the start through the first token that is at least c, or nothing if there is none.", range(6, 10)),
    "reverse if ends ordered": ("Reverse the sequence if its first token is larger (or smaller) than its last, otherwise leave it.", ("larger", "smaller")),
    "swap extremes": ("Exchange the first occurrence of the largest token and the first occurrence of the smallest.",),
    # reads whose position depends on the data
    "rotate by token": ("Rotate the sequence to the left (or right) by the value of its first token.", ("left", "right")),
    "rotate extreme to front": ("Rotate the sequence so that the first occurrence of its largest (or smallest) token comes first.", ("largest", "smallest")),
    "pointer": ("Read the token at the position named by the own token, with 8 and 9 meaning 0 and 1.",),
    "next to extreme": ("Every position gets the token right after (or before) the first occurrence of the largest (or smallest) one, wrapping around the end.", ("largest", "smallest"), SIDES),
    # comparisons by value
    "dense rank": ("The number of different values in the sequence that are smaller (or larger) than the own token.", ("smaller", "larger")),
    "next value up": ("The smallest value present that is larger than the own token, or the smallest of all for the largest token (or the same downwards).", ("up", "down")),
    "mirror rank": ("Exchange the largest value present with the smallest, the second largest with the second smallest, and so on.",),
    "out of order": ("The number of tokens out of order with the own one: larger ones before it plus smaller ones after it.",),
    "clamp to ends": ("Limit every token to the range between the first and the last token, whichever of them is larger.",),
    "peaks": ("Keep tokens strictly larger (or smaller) than each adjacent token and replace the others by 0 (or 9).", ("larger", "smaller")),
    "water level": ("The rain water held above the position: the smaller of the largest tokens to either side, own included, minus the own token.",),
    "common divisor": ("The greatest common divisor of the own token and the token k places before, wrapping around, with 0 and a giving a.", (1, 2, 3)),
    "toppling": ("Every token of at least c gives one unit to each of its two sides at the same time; units leaving the sequence are lost.", range(3, 9)),
    # the sequence as a number
    "decimal multiple": ("Read the sequence as an 8-digit number and multiply it by m, dropping the overflow.", range(2, 10)),
    "decimal quotient": ("Read the sequence as an 8-digit number and divide it by d, rounding down.", range(2, 7)),
}
KINDS = {"practice " + k: v[0] for k, v in SPEC.items()}
PARAMETERS = {"practice " + k: tuple(tuple(o) for o in v[1:]) for k, v in SPEC.items()}


def draw(name, rng):
    return (name, *(options[int(rng.integers(len(options)))] for options in PARAMETERS[name]))


def take(s, q):
    return np.take_along_axis(s, np.broadcast_to(q, s.shape), 1)


def pack(s, keep, fill):
    """Kept tokens to the left in order, the free end filled."""
    return np.where(P < keep.sum(1, keepdims=True), take(s, np.argsort(~keep, axis=1, kind="stable")), fill)


def everywhere(column):
    return np.repeat(np.asarray(column).reshape(-1, 1), N, 1)


def scan(s, step, start):
    """Left-to-right scan; step(state, column) -> state, which is also the answer."""
    out, state = np.empty_like(s), start
    for i in range(N):
        state = out[:, i] = step(state, s[:, i])
    return out


def apply(op, s, x):
    kind, *a = op
    kind = kind.removeprefix("practice ")
    s = np.array(s, dtype=np.int64)                                         # a copy: callers' arrays are never touched
    n, rows = len(s), np.arange(len(s))
    own, other = s[:, :, None], s[:, None, :]                               # [sequence, position, other position]
    before, after, same = P[None, :] < P[:, None], P[None, :] > P[:, None], np.eye(N, dtype=bool)
    upto = before | same
    count = lambda: (own == other).sum(2)
    present = lambda: (s[:, :, None] == np.arange(V)).any(1)                # [sequence, value]
    is_first = lambda: ~((own == other) & before).any(2)

    if kind == "running total":
        return (np.cumsum(s, 1) if a[1] == "before" else np.cumsum(s[:, ::-1], 1)[:, ::-1]) % a[0]
    if kind == "circular window total":
        return sum(np.roll(s, -k, 1) for k in range(a[0])) % V
    if kind == "restarting total":
        return scan(s, lambda t, c: np.where(c <= a[0], c, (t + c) % V), np.zeros(n, int))
    if kind == "total of larger":
        return (other * (other > own if a[0] == "larger" else other < own)).sum(2) % V
    if kind in ("window mean", "window median", "window range"):
        near = np.abs(P[None, :] - P[:, None]) <= a[0]
        size = near.sum(1)
        if kind == "window mean":
            return (s @ near.T.astype(int)) // size
        if kind == "window median":
            return np.sort(np.where(near, other, 99), 2)[:, P, (size - 1) // 2]
        return np.where(near, other, -1).max(2) - np.where(near, other, 99).min(2)
    if kind == "decaying average":
        t = s if a[0] == "left" else s[:, ::-1]
        out = scan(t, lambda h, c: (h + c) // 2, t[:, 0])
        return out if a[0] == "left" else out[:, ::-1].copy()
    if kind == "balance":
        left = np.cumsum(s, 1) - s
        return np.minimum(9, np.abs(left - (s.sum(1, keepdims=True) - left - s)))
    if kind == "block summary":
        b = s.reshape(n, N // a[0], a[0])
        return np.repeat({"max": b.max(2), "min": b.min(2), "sum": b.sum(2) % V}[a[1]], a[0], 1)
    if kind == "budget":
        return np.where(np.cumsum(s, 1) <= a[0], s, 0)

    if kind == "distinct so far":
        if a[0] == "before":
            return np.cumsum(is_first(), 1)
        last = ~((own == other) & after).any(2)
        return np.cumsum(last[:, ::-1], 1)[:, ::-1].copy()
    if kind == "first occurrence":
        hit = own == other
        return hit.argmax(2) if a[0] == "first" else N - 1 - hit[:, :, ::-1].argmax(2)
    if kind == "distance to repeat":
        hit = (own == other) & (before if a[0] == "before" else after)
        d = np.where(hit, np.abs(P[None, :] - P[:, None]), 99).min(2)
        return np.where(d == 99, 0, d)
    if kind == "what followed last time":
        j = np.where((own == other) & before, P, -1).max(2)
        return np.where(j >= 0, take(s, j + 1), s)                          # j = -1 reads position 0 and is discarded
    if kind == "most common":
        c = (s[:, :, None] == np.arange(V)).sum(1)
        c = c if a[0] == "most" else np.where(c > 0, -c, -99)
        return everywhere(c.argmax(1) if a[1] == "smaller" else V - 1 - c[:, ::-1].argmax(1))
    if kind == "appearance label":
        return take(np.cumsum(is_first(), 1) - 1, (own == other).argmax(2))
    if kind == "histogram":
        return (s[:, None, :] == (P + a[0])[None, :, None]).sum(2)
    if kind == "only unique":
        return np.where(count() == 1, s, a[0])
    if kind == "similar tokens":
        return (np.abs(own - other) <= a[0]).sum(2) - 1
    if kind == "partner for sum":
        hit = (own + other == a[0]) & ~same
        return np.where(hit.any(2), hit.argmax(2) + 1, 0)
    if kind == "move to front code":
        place, out = np.tile(np.arange(V), (n, 1)), np.empty_like(s)
        for i in range(N):
            out[:, i] = place[rows, s[:, i]]
            place += place < out[:, i:i + 1]
            place[rows, s[:, i]] = 0
        return out
    if kind == "self overlap":
        return np.stack([(s == np.roll(s, -k, 1)).sum(1) for k in range(N)], 1)

    if kind in ("run length", "run number"):
        change = np.zeros_like(s)
        change[:, 1:] = s[:, 1:] != s[:, :-1]
        number = np.cumsum(change, 1)
        return number if kind == "run number" else (number[:, :, None] == number[:, None, :]).sum(2)
    if kind == "next different":
        hit = (own != other) & (after if a[0] == "after" else before)
        q = hit.argmax(2) if a[0] == "after" else N - 1 - hit[:, :, ::-1].argmax(2)
        return np.where(hit.any(2), take(s, q), s)
    if kind == "records so far":
        beaten = (other >= own if a[0] == "larger" else other <= own) & before
        return np.cumsum(~beaten.any(2), 1)
    if kind == "span":
        blocks = (other > own if a[0] == "at most" else other < own) & before
        return P - np.where(blocks, P, -1).max(2)
    if kind == "worst drop so far":
        return np.maximum.accumulate(np.maximum.accumulate(s, 1) - s, 1)
    if kind == "nesting depth":
        return scan(s, lambda d, c: np.maximum(0, d + np.where(c >= a[0], 1, -1)), np.zeros(n, int))
    if kind == "switch":
        flip = s >= a[0]
        return np.where(flip | (np.cumsum(flip, 1) % 2 == 1), s, 0)
    if kind == "hold until change":
        return scan(s, lambda h, c: np.where(np.abs(c - h) >= a[0], c, h), s[:, 0])
    if kind == "fill blanks":
        t = s if a[1] == "left" else s[:, ::-1]
        q = np.maximum.accumulate(np.where(t >= a[0], P, -1), 1)
        out = np.where(q >= 0, take(t, np.maximum(q, 0)), t)
        return out if a[1] == "left" else out[:, ::-1].copy()

    if kind == "delete by parity":
        return pack(s, s % 2 == (1 if a[0] == "even" else 0), a[1])
    if kind == "remove duplicates":
        return pack(s, is_first(), a[0])
    if kind == "partition":
        low = s < a[0]
        return take(s, np.argsort(~low if a[1] == "front" else low, axis=1, kind="stable"))
    if kind == "bubble pass":
        t = s if a[0] == "larger" else -s
        top = np.maximum.accumulate(t, 1)
        out = np.concatenate([np.minimum(top[:, :-1], t[:, 1:]), top[:, -1:]], 1)
        return out if a[0] == "larger" else -out
    if kind == "sort alternate positions":
        k = 0 if a[0] == "even" else 1
        s[:, k::2] = np.sort(s[:, k::2], 1)
        return s
    if kind == "sort by frequency":
        return take(s, np.argsort(-count() * V + s, axis=1, kind="stable"))
    if kind == "zigzag sort":
        t = np.sort(s, 1)[:, [0, 7, 1, 6, 2, 5, 3, 4]]
        return t if a[0] == "smallest" else np.sort(s, 1)[:, [7, 0, 6, 1, 5, 2, 4, 3]]
    if kind == "sorted position":
        ahead = other < own if a[0] == "up" else other > own
        return (ahead | ((other == own) & before)).sum(2)
    if kind == "reverse blocks":
        start = P // a[0] * a[0]
        return s[:, start + np.minimum(start + a[0], N) - 1 - P]
    if kind == "reverse beginning":
        hit = s >= a[0]
        end = np.where(hit.any(1), hit.argmax(1), 0)[:, None]
        return take(s, np.where(P <= end, end - P, P))
    if kind == "reverse if ends ordered":
        test = s[:, :1] > s[:, -1:] if a[0] == "larger" else s[:, :1] < s[:, -1:]
        return np.where(test, s[:, ::-1], s)
    if kind == "swap extremes":
        i, j = s.argmax(1), s.argmin(1)
        top, low = s[rows, i], s[rows, j]
        s[rows, i], s[rows, j] = low, top
        return s

    if kind == "rotate by token":
        return take(s, (P + (s[:, :1] if a[0] == "left" else -s[:, :1])) % N)
    if kind == "rotate extreme to front":
        return take(s, (P + (s.argmax(1) if a[0] == "largest" else s.argmin(1))[:, None]) % N)
    if kind == "pointer":
        return take(s, s % N)
    if kind == "next to extreme":
        q = s.argmax(1) if a[0] == "largest" else s.argmin(1)
        return everywhere(s[rows, (q + (1 if a[1] == "after" else -1)) % N])

    if kind in ("dense rank", "mirror rank"):
        below = np.cumsum(present(), 1) - present()                         # different values smaller than each value
        size = present().sum(1, keepdims=True)
        rank = take_values(below, s)
        if kind == "dense rank":
            return rank if a[0] == "smaller" else size - 1 - rank
        values = np.argsort(~present(), axis=1, kind="stable")              # the present values, smallest first
        return take_values(values, size - 1 - rank)
    if kind == "next value up":
        if a[0] == "up":
            best = np.where(other > own, other, 99).min(2)
            return np.where(best == 99, s.min(1, keepdims=True), best)
        best = np.where(other < own, other, -1).max(2)
        return np.where(best == -1, s.max(1, keepdims=True), best)
    if kind == "out of order":
        return (((other > own) & before) | ((other < own) & after)).sum(2)
    if kind == "clamp to ends":
        return np.clip(s, np.minimum(s[:, :1], s[:, -1:]), np.maximum(s[:, :1], s[:, -1:]))
    if kind == "peaks":
        rival = np.abs(P[None, :] - P[:, None]) == 1
        beaten = (other >= own if a[0] == "larger" else other <= own) & rival
        return np.where(beaten.any(2), 0 if a[0] == "larger" else 9, s)
    if kind == "water level":
        return np.minimum(np.maximum.accumulate(s, 1), np.maximum.accumulate(s[:, ::-1], 1)[:, ::-1]) - s
    if kind == "common divisor":
        return np.gcd(s, np.roll(s, a[0], 1))
    if kind == "toppling":
        full = (s >= a[0]).astype(int)
        out = s - 2 * full
        out[:, 1:] += full[:, :-1]
        out[:, :-1] += full[:, 1:]
        return out

    if kind == "decimal multiple":
        out, carry = np.empty_like(s), np.zeros(n, int)
        for i in reversed(range(N)):
            carry, out[:, i] = np.divmod(s[:, i] * a[0] + carry, V)
        return out
    if kind == "decimal quotient":
        out, rest = np.empty_like(s), np.zeros(n, int)
        for i in range(N):
            out[:, i], rest = np.divmod(rest * V + s[:, i], a[0])
        return out
    raise KeyError(op[0])


def take_values(table, index):
    """table [sequence, value] read at index [sequence, position]."""
    return np.take_along_axis(table, index, 1)
