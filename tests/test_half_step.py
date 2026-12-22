"""Judging the half-step test on made-up answers."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from run_half_step import FORMATS, contexts, decide, judge


def test_registered_rule():
    assert decide({"a": (200, 100), "b": (100, 50), "c": (100, 50)}, 100) == "pass"
    assert decide({"a": (200, 100), "b": (100, 50), "c": (100, 50)}, 101) == "mixed"
    assert decide({"a": (200, 180), "b": (100, 90), "c": (100, 29)}, 10) == "mixed"
    assert decide({"a": (200, 50), "b": (100, 25), "c": (100, 24)}, 0) == "fail"
    assert decide({"a": (200, 60), "b": (100, 30), "c": (100, 30)}, 120) == "fail"
    assert decide({"a": (900, 900), "b": (100, 90), "c": (49, 49)}, 0) == "not testable"


@pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
def test_judge_counts_planted_mistakes(tmp_path):
    rng = np.random.default_rng(0)
    for name, (_, sep, top) in FORMATS.items():
        c = contexts(top)
        s, last = c[:, 1], c[:, 2] + (c[:, 0] - 1) * c[:, 1]
        number = np.arange(top + 1) + 1000
        said, prob = last + s, np.full(len(c), .2)
        pick = rng.permutation(np.flatnonzero(np.abs(s) >= 6))[:200]
        prob[pick] = .9
        said[pick[:120]] = (last + s // 2)[pick[:120]]
        said[pick[120:150]] = last[pick[120:150]]                          # repeat the last term; the other 50 are right
        np.savez(tmp_path / f"{name}.npz", contexts=c, answer=number[said], prob=prob, number=number,
                 sep=np.array([7, 8] if name == "arrow" else [7]))
    judge(tmp_path)
    r = json.loads((tmp_path / "report.json").read_text())
    assert (r["verdict"], r["deciding_mistakes"], r["predicted"]) == ("pass", 450, 360)
    assert r["comparisons_predicted"]["repeat last"] == 90 and r["by_format"]["arrow"] == [150, 120]
