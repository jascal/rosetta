"""Longer list edits, dependent steps and repairs mean the same in Datalog and in the search. Needs torch and souffle."""
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import expressions as ex
import list_programs as programs
from compose_program import judge
from recover_list_programs import cut

pytestmark = pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
RNG = np.random.default_rng(0)


def inputs():
    x = np.random.default_rng(0).integers(0, 10, (12, 8)).astype(np.int8)
    x[4:8] %= 3
    x[8] = 4
    return x


def sampled():
    """Some expressions from every part of the search space, on the list itself and after every edit."""
    r, x, out = random.Random(0), torch.from_numpy(inputs()).to(ex.D), []
    with torch.no_grad():
        for t, name in programs.streams(x):
            i = r.randrange(len(t))
            out.append((name(i), t[i].cpu().numpy()))
        for edit, left in programs.EDITS:
            s, seen = ex.apply(edit, x), {}
            extra = [("outer", q) for q in [left or ex.const(ex.N), ex.LAST]]
            parts = [(name, t) for t, name in programs.streams(s, extra, {"outer": (x, seen)})]
            for name, t in r.sample(parts, 3):
                i = r.randrange(len(t))
                out.append((("then", edit, name(i)), t[i].cpu().numpy()))
            if left:
                e = cut(("then", edit, ex.agg("sum", "up to here")), left)
                out.append((e, ex.apply(e, x).cpu().numpy()))
    twice = ("then", ex.READS[4], ("then", ex.SORTED[0], ex.b2("+", ("outer", ("outer", ex.OWN)), ex.b2("+", ("outer", ex.OWN), ex.OWN))))
    return out + [(twice, None)]


CASES = sampled()


@pytest.mark.parametrize("part", range(8))
def test_streams_names_and_datalog_agree(part):
    x = inputs()
    for e, stream in CASES[part::8]:
        with torch.no_grad():
            y = ex.apply(e, torch.from_numpy(x).to(ex.D)).cpu().numpy()
        assert stream is None or (y == stream).all(), e
        clauses = ex.rules(e, "tok", "b")
        text = [".decl query(i:number, p:number)", ".input query", ".decl cdecide(inst:number, out:number)", *ex.declared(clauses, "tok"), *clauses, "cdecide(I,V) :- query(I,P), b(I,P,V)."]
        assert judge(("\n".join(text) + "\n", x, y)) == {"ndomain": 96, "nmiss": 0, "nuncov": 0, "nmissing": 0, "ninvalid": 0}, e


def test_nested_steps_see_the_earlier_lists():
    x = torch.from_numpy(inputs()).to(ex.D)
    want = (x.int() + x.flip(1).int() + x.flip(1).sort(1).values.int()) % 10
    assert (ex.apply(CASES[-1][0], x) == want).all()


def test_repairs_explain_the_places_a_view_leaves():
    x = torch.from_numpy(RNG.integers(0, 10, (40, 8)).astype(np.int8)).to(ex.D)
    top, low = x.amax(1, keepdim=True), x.amin(1, keepdim=True)
    y = torch.where((x == top) | (x == low), top - low, x)
    r = programs.Repairs(x[:32], y[:32])
    e = ex.b2("-", ex.TOPS[0], ex.TOPS[6])
    r.feed(ex.apply(e, x[:32])[None], lambda i: ("expression", e))
    assert (ex.apply(r.joined((x, y))[0], x) == y).all()
