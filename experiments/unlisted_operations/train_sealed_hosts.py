"""Train the test models of one round: two operations, one from a sealed batch. FROZEN: see docs/unlisted-operations-protocol.md.

usage: train_sealed_hosts.py SEALED_FILE ROUND(1-6) OUT_DIR
Prints accuracies only; the programs go to OUT_DIR/programs.json, which nobody opens before the round is judged.
"""
import importlib.util
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import generate_programs as g
import train_program_hosts as t

MODELS, STEPS = 30, 8000


def main():
    path, number, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    spec = importlib.util.spec_from_file_location("sealed_operations", path)
    sealed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sealed)
    kinds, known_draw, known_apply = sealed.BATCHES[number - 1], g.draw_operation, g.apply
    assert len(kinds) == 8
    g.apply = lambda op, s, x: sealed.apply(op, s, x) if op[0] in sealed.KINDS else known_apply(op, s, x)
    rng, used, ps = np.random.default_rng([20261222, number]), set(), []
    for i in range(MODELS):                                                 # kinds take turns; every second lap swaps the order
        kind, sealed_first = kinds[i % 8], (i + i // 8) % 2 == 0
        g.draw_operation = lambda r, first: tuple(sealed.draw(kind, r)) if first == sealed_first else known_draw(r, first)
        ps.append(g.draw_program(2, rng, used))
    t.programs = lambda *_: ps
    sys.argv = ["", "2", str(950 + number), out, str(MODELS), str(STEPS)]
    t.main()


if __name__ == "__main__":
    main()
