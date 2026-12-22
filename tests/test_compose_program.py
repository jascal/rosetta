"""Every step means the same in Datalog and in the search; composed rules are recovered; noise is not. Needs torch and souffle."""
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from compose_program import MERGES, STEPS, clauses, circuit, judge, run, search

pytestmark = pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
RNG = np.random.default_rng(0)
CASES = [[("step", s)] for s in STEPS] + [[("step", ("offset", 1)), ("merge", m)] for m in MERGES]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("part", range(4))
def test_every_step_equals_its_datalog(part):
    x = RNG.integers(0, 10, (12, 8)).astype(np.int8)
    x[6:] %= 3
    for chain in CASES[part::4]:
        with torch.no_grad():
            y = run(chain, torch.from_numpy(x).to(DEVICE)).cpu().numpy()
        assert judge((circuit(chain), x, y)) == {"ndomain": 96, "nmiss": 0, "nuncov": 0, "nmissing": 0, "ninvalid": 0}, chain


def test_composition_is_found_and_noise_is_not():
    x = RNG.integers(0, 10, (4000, 8))
    down = np.sort(x, 1)[:, ::-1]
    target = np.where(np.arange(8) < 3, np.maximum.accumulate(down[:, ::-1], 1), x)
    with torch.no_grad():
        for y, good in ((target, True), (RNG.integers(0, 10, x.shape), False)):
            chain, agree = search(*(torch.from_numpy(a.astype(np.int8)).to(DEVICE) for a in (x, y)))
            assert (agree == 1 and clauses(chain) <= 6) if good else agree < .3
