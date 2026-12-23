"""The guided search for long chains: lookups agree with direct comparison, and planted chains are found. Needs torch."""
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import compose_program as old
import recover_long_programs as long

D = old.D


def sequences(n, seed=0):
    x = torch.randint(0, 10, (n, 8), generator=torch.Generator(D).manual_seed(seed), device=D, dtype=torch.int8)
    x[::2] %= 4
    return x


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(long, "KEPT", 20_000)
    monkeypatch.setattr(long, "PARENTS", (40, 40))
    monkeypatch.setattr(long, "THREE", 3)


def test_lookups_agree_with_direct_comparison():
    x = sequences(400)
    y = old.run([("step", ("sort up", 0)), ("step", ("rotate", 3))], x)
    s = long.Search(x, y, None)
    rows = s.endings.rows
    t = torch.cat([old.steps(s.xm[None, :rows])[0], sequences(50, 5)[None, :rows], s.ym[None, :rows]])
    stepped, mapped = s.endings.near(t)
    direct = (s.children(t, s.xm[:rows]) == s.ym[:rows]).flatten(2).all(2).any(1)
    assert direct.any() and set(stepped.tolist()) == set(direct.nonzero()[:, 0].tolist())
    whole = (old.table_misses(t, s.ym[:rows]) == 0).nonzero()[:, 0].tolist()
    assert set(whole) <= set(mapped.tolist())                               # rows are checked one by one: necessary, not sufficient


def test_a_stream_the_states_hold_scores_above_one_they_do_not():
    x = sequences(128)
    held, absent = (old.run([("step", k)], x) for k in (("count larger", (-7, 0)), ("count smaller", (0, 2))))
    mix = torch.nn.functional.one_hot(held.flatten().long(), 10).float() @ torch.randn(10, 24, generator=torch.Generator(D).manual_seed(1), device=D)
    g = long.Guide(x, [mix])
    both = torch.stack([held, absent])
    assert g.exact(both).diff() < 0 and g.quick(both)[:, 0].diff() < 0
    turned = torch.nn.functional.one_hot(held.roll(-3, 1).flatten().long(), 10).float() @ torch.randn(10, 24, generator=torch.Generator(D).manual_seed(1), device=D)
    a, b = long.Guide(x, [turned]).quick(held[None])[0].tolist()            # only a moved copy is in the states
    assert b > 2 * a


@pytest.mark.parametrize("chain", [
    [("step", ("count larger", (-7, 0))), ("merge", ("sum mod", 0)), ("step", ("sort up", 0)), ("step", ("max", (-1, 0)))],
    [("step", ("closest larger", "before")), ("merge", ("difference", 0)), ("table", {v: (3 * v + 1) % 10 for v in range(10)})]])
def test_short_planted_chains_are_found_without_a_guide(chain, monkeypatch):
    monkeypatch.setattr(long, "KEPT", 150_000)
    x = sequences(2000)
    y = old.run(chain, x)
    found, agree, _ = long.Search(x, y, None).go()
    assert agree == 1 and (old.run(found, x) == y).all()


def test_answers_are_matched_to_their_sequences():
    x = sequences(300)
    y = old.run([("step", ("sort up", 0))], x)
    pick = torch.tensor([5, 250, 17], device=D)
    assert (long.answers_on(x[pick], x, y) == y[pick]).all()
