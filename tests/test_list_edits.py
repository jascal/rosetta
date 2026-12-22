"""List edits and assembled expressions mean the same in Datalog and in the search. Needs torch and souffle."""
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import expressions as ex
import list_edits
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
        for t, name in list_edits.all_streams(torch.from_numpy(inputs()).to(ex.D)):
            out += [name(r.randrange(len(t)))]
    out = r.sample(out, min(260, len(out)))
    s = ex.OWN
    out += list_edits.FIRST_EDITS + list_edits.views()[::4] + list_edits.list_tests()[::25] + list_edits.pick_tests()[::9]
    out += [ex.agg("product", w, ex.const(4), "<", s, s, ex.const(1)) for w in ("all", "before")] + [("map", ((0, 3), (1, 3), (2, 0), (3, 5), (4, 9), (5, 1), (6, 2), (7, 2), (8, 0), (9, 4)), ex.b2("-", ex.PLACE, s))]
    general = ex.wide.STEPS
    out += [("pick", (0, 1, 1, 2, 0, 0, 2, 1), (s, ("step", "general", general[r.randrange(len(general))]), ex.READS[4])) for _ in range(6)]
    return out


CASES = sampled()


def test_assembler_joins_places_and_cases():
    x = torch.from_numpy(RNG.integers(0, 10, (40, 8)).astype(np.int8)).to(ex.D)
    by_place = torch.where(ex.P < 3, x.flip(1), torch.where(ex.P == 3, 7, x))
    by_case = torch.where(x[:, :1] < x[:, 1:2], x.flip(1), x)
    parts = list_edits.Assembler(x, torch.stack([by_place, by_case]))
    parts.feed(torch.stack([x, x.flip(1), torch.full_like(x, 7)]), lambda i: ("expression", [ex.OWN, ex.READS[4], ex.const(7)][i]))
    for m, y in enumerate((by_place, by_case)):
        assert any((ex.apply(e, x) == y).all() for e in parts.joined(m))


@pytest.mark.parametrize("part", range(4))
def test_list_edits_equal_their_datalog(part):
    x = inputs()
    for e in CASES[part::4]:
        with torch.no_grad():
            y = ex.apply(e, torch.from_numpy(x).to(ex.D)).cpu().numpy()
        clauses = ex.rules(e, "tok", "b")
        text = [".decl query(i:number, p:number)", ".input query", ".decl cdecide(inst:number, out:number)", *ex.declared(clauses, "tok"), *clauses, "cdecide(I,V) :- query(I,P), b(I,P,V)."]
        assert judge(("\n".join(text) + "\n", x, y)) == {"ndomain": 96, "nmiss": 0, "nuncov": 0, "nmissing": 0, "ninvalid": 0}, e
