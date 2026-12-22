"""Derived steps mean the same in Datalog and in the search. Needs torch and souffle."""
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import derived_steps as deep
import rich_steps as rich
from compose_program import judge

pytestmark = pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
R = random.Random(0)
kinds = (deep.ORDERS, deep.GATHERS, deep.DIGITS, deep.PERMUTES, deep.CASES, deep.PAIRS)
CASES = [("match", *R.choice([m for m in deep.MATCHES if m[2] == d]), R.choice(rich.OUTPUTS)) for d in deep.DERIVED[1:]]
CASES += [("match", *R.choice([m for m in deep.MATCHES if m[0] == q and m[1] == r]), R.choice(rich.OUTPUTS)) for q in deep.QUERIES for r in ("=", "!=", "<", ">")]
CASES += [s for k in kinds for s in R.sample(k, 60)] + deep.NEARS + [R.choice([c for c in deep.CASES if t in c]) for t in deep.SIMPLE]


@pytest.mark.parametrize("part", range(4))
def test_derived_steps_equal_their_datalog(part):
    rng = np.random.default_rng(part)
    x = rng.integers(0, 10, (12, 8)).astype(np.int8)
    x[4:8] %= 3
    x[8] = 4
    text = [".decl query(i:number, p:number)", ".input query", ".decl cdecide(inst:number, out:number)"]
    for step in CASES[part::4]:
        with torch.no_grad():
            y = deep.apply(step, torch.from_numpy(x).to(rich.D)).cpu().numpy()
        circuit = "\n".join([*text, *sum(deep.program(step, "tok", "b"), []), "cdecide(I,V) :- query(I,P), b(I,P,V)."]) + "\n"
        assert judge((circuit, x, y)) == {"ndomain": 96, "nmiss": 0, "nuncov": 0, "nmissing": 0, "ninvalid": 0}, step
