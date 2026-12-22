"""Judging the number-sequence task on made-up answers."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from run_number_sequence import contexts, decide, judge


def test_registered_rule():
    ok = {2: (900, 0), -1: (900, 0), 5: (100, 0)}
    assert decide((1900, 19), ok) == "pass"
    assert decide((1900, 20), ok) == "mixed"
    assert decide((1900, 5), {**ok, 5: (100, 6)}) == "mixed"
    assert decide((1900, 5), {**ok, 7: (99, 50)}) == "pass"
    assert decide((1900, 96), ok) == "fail"
    assert decide((999, 0), ok) == "not testable"
    assert decide((1900, 0), {**ok, 5: (99, 0)}) == "not testable"


@pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
def test_judge_counts_planted_errors(tmp_path):
    c = contexts()
    assert len(c) == 31830
    number = np.arange(558) + 1000
    answer = number[c[:, 2] + c[:, 0] * c[:, 1]].copy()
    prob = np.where(np.isin(c[:, 1], (1, 2, -1, 5)), .8, .2)
    sure2 = np.flatnonzero((c[:, 1] == 2) & (prob > .5))
    answer[sure2[:7]] = 5                                                   # not a number token
    answer[np.flatnonzero(c[:, 1] == 1)[:50]] = 5                           # step 1 must not matter
    np.savez(tmp_path / "h.npz", contexts=c, answer=answer, prob=prob, number=number, comma=9)
    judge(tmp_path / "h.npz", tmp_path / "o.json")
    r = json.loads((tmp_path / "o.json").read_text())
    assert r["verdict"] == "pass" and r["counts"]["deciding"]["nmiss"] == 7 == r["by_step"]["2"]["mismatches"]
    assert r["counts"]["step 1, confident"]["nmiss"] == 50 and r["answers_not_a_number_on_deciding"] == 7
