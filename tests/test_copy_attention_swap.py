"""The verdict table and donor rules of docs/copy-attention-prereg.md, without a model."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
pytest.importorskip("torch")
pytest.importorskip("transformers")
from run_copy_attention_swap import draw, judge, label, rate


def test_label_table():
    assert label(.9, .9, .4) == "not attention"
    assert label(.8, .3, .9) == "wrong place"
    assert label(.3, .8, .9) == "weak signal"
    assert label(.2, .3, .9) == "needs both"
    assert label(.6, .5, .9) == "mixed"


def test_donors_never_share_the_current_word():
    current = np.array([1, 1, 2, 3, 3])
    got = draw(np.random.default_rng(0), np.array([0, 2, 3]), np.array([1, 4]), current)
    assert got[0] == 4 and got[1] in (1, 4) and got[2] == 1
    assert draw(np.random.default_rng(0), np.array([0]), np.array([1]), current)[0] == -1


def test_equal_word_weighting():
    assert rate(np.array([[1.], [1.], [1.], [0.]]), np.array([5, 5, 5, 6]))[0] == .5


def _study(reverse_breaks):
    rows = np.array([(d, last, 0, w, *[0] * 6) for d in (0, 1) for last in (11, 12, 13) for w in (7, 8) for _ in range(5)])
    hit = np.zeros((len(rows), 2, 3, 3), bool)
    hit[rows[:, 0] == 0, 0] = [True, False, True]             # success donors: where and both repair
    hit[rows[:, 0] == 1, 1] = [not b for b in reverse_breaks]
    return judge(rows, hit)


def test_reverse_direction_must_agree():
    assert _study((True, False, True))["verdict"] == "wrong place"
    assert _study((False, True, True))["verdict"] == "mixed"
