"""General steps mean the same in Datalog and in the search. Needs torch and souffle."""
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from compose_program import judge
from general_steps import OUTPUTS, RELATIONS, STEPS, WINDOWS
from recover_unlisted import circuit, run

pytestmark = pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
RNG = np.random.default_rng(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
W, R = list(WINDOWS), list(RELATIONS)
CASES = [(W[i % len(W)], R[(7 * i + i // len(R)) % len(R)], *OUTPUTS[i % len(OUTPUTS)]) for i in range(len(OUTPUTS) * 8)]     # every output 8 times
CASES += [(w, r, "last 2", "own") for w in W for r in ("any", "larger")] + [("before", r, o, d) for r in R for o, d in (("count", 0), ("first 1", 0))]
CASES += [STEPS[i] for i in RNG.choice(len(STEPS), 200, replace=False)]


@pytest.mark.parametrize("part", range(4))
def test_general_steps_equal_their_datalog(part):
    x = RNG.integers(0, 10, (12, 8)).astype(np.int8)
    x[4:8] %= 3
    x[8] = 4
    for step in CASES[part::4]:
        chain = [("general", step)]
        with torch.no_grad():
            y = run(chain, torch.from_numpy(x).to(DEVICE)).cpu().numpy()
        assert judge((circuit(chain), x, y)) == {"ndomain": 96, "nmiss": 0, "nuncov": 0, "nmissing": 0, "ninvalid": 0}, step
