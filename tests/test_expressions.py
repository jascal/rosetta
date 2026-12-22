"""Expressions mean the same in Datalog and in the search. Needs torch and souffle."""
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import expressions as ex
from compose_program import judge

pytestmark = pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
RNG = np.random.default_rng(0)


def inputs():
    x = RNG.integers(0, 10, (12, 8)).astype(np.int8)
    x[4:8] %= 3
    x[8] = 4
    return x


def sampled():
    """A few expressions from every part of the search space, then every kind of node on its own."""
    r, out = random.Random(0), []
    with torch.no_grad():
        for t, name in ex.all_streams(torch.from_numpy(inputs()).to(ex.D)):
            out += [name(r.randrange(len(t)))]
    out = r.sample(out, min(260, len(out)))
    s = ex.OWN
    out += [ex.b2(h, a, b) for h in ex.FREE for a, b in ((s, ex.PLACE), (ex.FIRST, s))] + [("bin", h, a, ex.const(3)) for h in "%/" for a in (s, ex.b2("-", s, ex.const(5)))]
    out += [ex.agg(k, w, s, rel, s, ex.PLACE, ex.const(9)) for k in ex.KINDS for w in ("others", "before") for rel in ("=", "<", "within 2")]
    out += [ex.agg("sum", "all", ex.PLACE, rel, ex.PLACE) for rel in ex.RELS]
    out += [("fold", w, "C", t, "B+1", "0") for t in ex.TESTS for w in ("right", "left")] + [("fold", "right", b, "C>L", m, "B") for m in (*ex.MOVES, *ex.CARRY) if m != "B" for b in ("0", "C>=5")]
    return out


CASES = sampled()


@pytest.mark.parametrize("part", range(4))
def test_expressions_equal_their_datalog(part):
    x = inputs()
    for e in CASES[part::4]:
        with torch.no_grad():
            y = ex.apply(e, torch.from_numpy(x).to(ex.D)).cpu().numpy()
        clauses = ex.rules(e, "tok", "b")
        text = [".decl query(i:number, p:number)", ".input query", ".decl cdecide(inst:number, out:number)", *ex.declared(clauses, "tok"), *clauses, "cdecide(I,V) :- query(I,P), b(I,P,V)."]
        assert judge(("\n".join(text) + "\n", x, y)) == {"ndomain": 96, "nmiss": 0, "nuncov": 0, "nmissing": 0, "ninvalid": 0}, e
