"""The search for the closest rule: planted rules survive wrong answers, and the counts are those of the checker. Needs torch."""
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import compose_program as old
import search_imperfect_rules as rules

CHAIN = [("step", ("max", (-7, 0))), ("merge", ("sum mod", 0))]


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setattr(rules, "KEPT", 2_000)
    monkeypatch.setattr(rules, "CARRIED", (30, 30))
    monkeypatch.setattr(rules, "FINALISTS", 20)
    monkeypatch.setattr(rules, "LEARN", 300)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 10, (400, 8)).astype(np.int8)
    y = old.run(CHAIN, torch.from_numpy(x).to(old.D)).cpu().numpy()
    wrong = rng.random(y.shape) < .1
    y = np.where(wrong, (y + 1) % 10, y).astype(np.int8)
    for i in range(2):
        np.savez(tmp_path / f"task{i:02d}.npz", x=x, answer=y, confidence=np.ones(y.shape), states=rng.normal(size=(rules.PROBE * 8, 14 * 48)).astype(np.float16) / 100)
    return tmp_path / "task01.npz", wrong


@pytest.mark.parametrize("how", ["own", "answers", "both", "other", "none"])
def test_a_planted_rule_is_found_despite_wrong_answers(task, how):
    from concurrent.futures import ProcessPoolExecutor

    path, wrong = task
    with ProcessPoolExecutor(2) as pool:
        r = rules.study(path, how, pool)
    assert r["agreement"] == pytest.approx(1 - wrong[300:].mean())
    assert r["counts"]["nmiss"] == wrong[300:].sum() and r["counts"]["ndomain"] == 800
