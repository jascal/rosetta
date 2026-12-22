"""Test models outside the three levels; exploratory, they count for nothing. usage: train_beyond_levels.py longer4|longer5|unfamiliar OUT_DIR

longerN: chains of N operations from the frozen generator. unfamiliar: two operations, one of them of a kind the recovery method has no
step for: sum over a window (mod 10), second largest in a window, or the token two larger tokens back.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import generate_programs as g
import train_program_hosts as t

known_draw, known_apply = g.draw_operation, g.apply


def draw(rng, kind):
    return ("odd " + kind, list(g.SCOPES)[rng.integers(3)])                 # before, after or all


def apply(op, s, x):
    if not op[0].startswith("odd "):
        return known_apply(op, s, x)
    inside = g.SCOPES[op[1]] | np.eye(g.LENGTH, dtype=bool)
    grid = np.where(inside, s[:, None, :], -1)
    if op[0] == "odd window sum":
        return np.where(inside, s[:, None, :], 0).sum(2) % 10
    if op[0] == "odd second largest":
        two = np.sort(grid, 2)[:, :, -2]
        return np.where(two < 0, s, two)
    hit = (s[:, None, :] > s[:, :, None]) & g.SCOPES["before"]              # second closest larger value before, else the own value
    rank = np.cumsum(hit[:, :, ::-1], 2)[:, :, ::-1]
    second = hit & (rank == 2)
    return np.where(second.any(2), np.take_along_axis(s, second.argmax(2), 1), s)


def main():
    kind, out = sys.argv[1:]
    rng, used = np.random.default_rng([20261221, 77, len(kind), ord(kind[-1])]), set()
    if kind.startswith("longer"):
        level = int(kind[-1])
        ps = [g.draw_program(level, rng, used) for _ in range(30)]
    else:
        level, ps, odd = 2, [], ["window sum", "second largest", "second closest larger"]
        g.apply = apply
        for i in range(30):
            def one(r, first, where=i % 2, name=odd[i % 3]):
                return draw(r, name) if first == (where == 0) else known_draw(r, first)
            g.draw_operation = one
            ps.append(g.draw_program(2, rng, used))
    t.programs = lambda *_: ps
    sys.argv = ["", str(level), str(900 + level), out]
    t.main()


if __name__ == "__main__":
    main()
