"""Random sequence programs at three levels: one, two or three combined operations. FROZEN: see docs/generated-programs-levels.md.

A program maps 8 tokens (0..9) to 8 answers (0..9). It is a chain: each operation rewrites a stream that starts as the tokens;
"combine" and "choose" also look back at the tokens. Learners must never import this file.
"""
import numpy as np

LENGTH, SYMBOLS = 8, 10
P = np.arange(LENGTH)
SCOPES = {"before": P[None, :] < P[:, None], "after": P[None, :] > P[:, None], "all": np.ones((LENGTH, LENGTH), bool),
          "two before": (P[None, :] < P[:, None]) & (P[None, :] >= P[:, None] - 2),
          "two after": (P[None, :] > P[:, None]) & (P[None, :] <= P[:, None] + 2), "neighbours": np.abs(P[None, :] - P[:, None]) == 1}
RELATIONS = {"equal": np.equal, "smaller": np.less, "larger": np.greater}


def inputs(count, rng):
    """The training distribution: half uniform tokens, half drawn from 2 to 5 symbols."""
    x = rng.integers(0, SYMBOLS, (count, LENGTH))
    few = rng.random(count) < .5
    palette = rng.random((count, SYMBOLS)).argsort(1)
    pick = (rng.random((count, LENGTH)) * rng.integers(2, 6, (count, 1))).astype(int)
    return np.where(few[:, None], np.take_along_axis(palette, pick, 1), x)


def draw_operation(rng, first):
    kinds = ["move", "extreme", "count related", "count threshold", "sort", "nearest"] + ([] if first else ["map", "combine", "choose"])
    kind = kinds[rng.integers(len(kinds))]
    one = lambda options: options[rng.integers(len(options))]
    scope = one(list(SCOPES))
    if kind == "move":
        how = one(["offset", "rotate", "mirror", "fixed"])
        return kind, how, {"offset": int(one([-4, -3, -2, -1, 1, 2, 3, 4])), "rotate": int(rng.integers(1, LENGTH)), "mirror": 0,
                           "fixed": int(rng.integers(LENGTH))}[how]
    if kind == "extreme":
        return kind, one(["max", "min"]), scope
    if kind == "count related":
        return kind, one(list(RELATIONS)), scope
    if kind == "count threshold":
        how = one(["equal", "at least"])
        return kind, how, int(rng.integers(0, 10) if how == "equal" else rng.integers(2, 9)), scope
    if kind == "sort":
        how = one(["up", "down", "rank"])
        return kind, how, int(rng.integers(LENGTH)) if how == "rank" else 0
    if kind == "nearest":
        return kind, one(["smaller", "larger"]), one(["before", "after"]), one(["closest", "farthest"])
    if kind == "map":
        return kind, tuple(int(v) for v in rng.integers(0, SYMBOLS, SYMBOLS))
    if kind == "combine":
        return kind, one(["max", "min", "sum mod 10", "difference"])
    how = one(["position below", "even position", "token at least", "stream above token"])
    return kind, how, {"position below": int(rng.integers(2, 7)), "token at least": int(rng.integers(3, 8))}.get(how, 0)


def apply(op, s, x):
    kind, *a = op
    pairs = s[:, None, :], s[:, :, None]                                   # [sequence, position, other position]
    if kind == "move":
        q = {"offset": P + a[1], "rotate": (P + a[1]) % LENGTH, "mirror": P[::-1], "fixed": np.full(LENGTH, a[1])}[a[0]]
        return s[:, np.where((q >= 0) & (q < LENGTH), q, P)]                # outside the sequence: keep the own value
    if kind == "extreme":
        inside = SCOPES[a[1]] | np.eye(LENGTH, dtype=bool)
        return np.where(inside, pairs[0], -1).max(2) if a[0] == "max" else np.where(inside, pairs[0], 99).min(2)
    if kind == "count related":
        return (RELATIONS[a[0]](*pairs) & SCOPES[a[1]]).sum(2)
    if kind == "count threshold":
        hit = s == a[1] if a[0] == "equal" else s >= a[1]
        return (hit[:, None, :] & (SCOPES[a[2]] | np.eye(LENGTH, dtype=bool))).sum(2)
    if kind == "sort":
        order = np.sort(s, 1)
        return {"up": order, "down": order[:, ::-1], "rank": np.repeat(order[:, a[1]:a[1] + 1], LENGTH, 1)}[a[0]]
    if kind == "nearest":
        hit = RELATIONS[a[0]](*pairs) & SCOPES[a[1]]
        distance = np.abs(P[None, :] - P[:, None])
        score = np.where(hit, LENGTH - distance if a[2] == "closest" else distance, 0)
        return np.where(hit.any(2), np.take_along_axis(s, score.argmax(2), 1), s)
    if kind == "map":
        return np.array(a[0])[s]
    if kind == "combine":
        return {"max": np.maximum(s, x), "min": np.minimum(s, x), "sum mod 10": (s + x) % 10, "difference": np.abs(s - x)}[a[0]]
    test = {"position below": np.broadcast_to(P < a[1], s.shape), "even position": np.broadcast_to(P % 2 == 0, s.shape),
            "token at least": x >= a[1], "stream above token": s > x}[a[0]]
    return np.where(test, s, x)


def execute(program, x):
    s = x
    for op in program:
        s = apply(op, s, x)
    return s


def single_token_share(x, y):
    """Best share of answers explained by the current token alone."""
    count = np.zeros((SYMBOLS, SYMBOLS), int)
    np.add.at(count, (x.ravel(), y.ravel()), 1)
    return count.max(1).sum() / count.sum()


PROBE = inputs(4000, np.random.default_rng(123456))


def draw_program(level, rng, used):
    """A program whose operations all matter, that no token table solves, and whose behaviour is not in `used` (updated)."""
    while True:
        program = [draw_operation(rng, i == 0) for i in range(level)]
        y = execute(program, PROBE)
        key = y.astype(np.int8).tobytes()
        if y.max() >= SYMBOLS or key in used or np.bincount(y.ravel()).max() > .8 * y.size or single_token_share(PROBE, y) >= .98:
            continue
        shorter = [program[:i] + program[i + 1:] for i in range(level)] if level > 1 else []
        if any((execute(q, PROBE) == y).mean() >= .98 for q in shorter):
            continue
        used.add(key)
        return program


def programs(level, group, count):
    """The first `count` programs of a group: 0 is development, r is the test set of round r. No behaviour occurs in two groups."""
    used = set()
    for g in range(group + 1):
        rng = np.random.default_rng([20261221, level, g])
        drawn = [draw_program(level, rng, used) for _ in range(DEVELOPMENT[level] if g == 0 else TEST)]
    return drawn[:count]


DEVELOPMENT, TEST = {1: 12, 2: 40, 3: 40}, 30
