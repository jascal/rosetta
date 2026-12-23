"""Train models on long chains of operations from the frozen generator. usage: train_models.py LENGTH GROUP OUT_DIR COUNT [any]

GROUP 0 is development; r is the test set of round r. No behaviour occurs in two groups, nor in the sets used before (train_beyond_levels.py).
A value table may stand only where the search can put one: last, or before a final "combine" or "choose" with nothing but moves between.
With "any" this limit is dropped (the extra set). Also writes control_weights.pt, the random networks behind controlNN.npz.
"""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import generate_programs as g
import train_program_hosts as t

COUNT, STEPS = 40, 8000


def reachable(program):
    for i, op in enumerate(program):
        after = [o[0] for o in program[i + 1:]]
        if op[0] == "map" and set(after) - {"move", "map"} and (set(after[:-1]) - {"move", "map"} or after[-1] not in ("combine", "choose")):
            return False
    return True


def draw(length, group, count, limited=True):
    used = set()
    old = np.random.default_rng([20261221, 77, 7, ord(str(length))])        # the draws of "longer4" and "longer5"
    for _ in range(30):
        g.draw_program(length, old, used)
    for r in range(group + 1):
        for kind in (True, False):                                          # limited, then unlimited: each avoids everything drawn before it
            last = (r, kind) == (group, limited)
            rng, out = np.random.default_rng([20261222, 5, length, r, int(kind)]), []
            while len(out) < (count if last else COUNT):
                p = g.draw_program(length, rng, used)
                if not kind or reachable(p):
                    out.append(p)
            if last:
                return out


if __name__ == "__main__":
    length, group, out, count = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    limited = "any" not in sys.argv
    ps = draw(length, group, count, limited)
    t.programs = lambda *_: ps
    seed = 500 + group + (0 if limited else 50)
    sys.argv = ["", str(length), str(seed), str(out), str(count), str(STEPS)]
    maker = torch.Generator("cuda").manual_seed(length * 1000 + seed)       # as in the trainer: first the models, then the untrained copies
    t.init(count, maker)
    blank = {k: v.detach() for k, v in t.init(count, maker).items()}
    t.main()
    x = np.load(out / "control00.npz")
    assert (t.answers(blank, x["x"].astype(np.int64)[:500])[0][0] == x["answer"][:500]).mean() > .99, "these are not the controls"
    torch.save({k: v.half().cpu() for k, v in blank.items()}, out / "control_weights.pt")
