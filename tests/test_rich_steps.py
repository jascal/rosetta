"""Rich steps mean the same in Datalog and in the search. Needs torch and souffle."""
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import rich_steps as rich
from compose_program import judge

pytestmark = pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
R = random.Random(0)
some = lambda feature, value: R.choice([f for f in rich.FILTERS if f[feature] == value])
LOOKS = [("look", *some(i, v), o) for i, names in ((1, rich.NAMES), (3, rich.KEYS), (2, list(rich.RELATIONS)), (4, list(rich.WINDOWS))) for v in names
         for o in R.sample(rich.OUTPUTS, 2)]
LOOKS += [("look", *R.choice(rich.FILTERS), o) for o in rich.OUTPUTS for _ in range(2)]
SCANS = [R.choice([s for s in rich.SCANS if s[i] == v]) for i, names in ((3, rich.CONDITIONS), (4, rich.UPDATES), (5, rich.UPDATES), (2, rich.STARTS)) for v in names]
CASES = LOOKS + SCANS + R.sample(rich.SCANS, 40) + rich.CLIMBS + [R.choice([b for b in rich.BLENDS if b[2] == h]) for h in rich.HOWS for _ in range(4)]


@pytest.mark.parametrize("part", range(4))
def test_rich_steps_equal_their_datalog(part):
    rng = np.random.default_rng(part)
    x = rng.integers(0, 10, (12, 8)).astype(np.int8)
    x[4:8] %= 3
    x[8] = 4
    text = [".decl query(i:number, p:number)", ".input query", ".decl cdecide(inst:number, out:number)"]
    for step in CASES[part::4]:
        with torch.no_grad():
            y = rich.apply(step, torch.from_numpy(x).to(rich.D)).cpu().numpy()
        circuit = "\n".join([*text, *rich.declarations("b"), *rich.step_rules(step, "tok", "b"), "cdecide(I,V) :- query(I,P), b(I,P,V)."]) + "\n"
        assert judge((circuit, x, y)) == {"ndomain": 96, "nmiss": 0, "nuncov": 0, "nmissing": 0, "ninvalid": 0}, step
