"""The word-pair guard fires only where an allow rule matches, and equiv.dl rejects a rule that covers a miss."""
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from certify_exhaustive_copy_guard import run
from select_exhaustive_copy_guard import coverage, greedy

pytestmark = pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
SEP = 9
# Two sequences: separator, then four slot words, repeated. Last position 6 is phase 1, block 2.
TOKENS = np.array([[SEP, 11, 21, 31, 41, SEP, 11, 21], [SEP, 12, 21, 31, 41, SEP, 12, 21]])


def verdict(tmp_path, allow, rows, answers=(21, 21)):
    refs = np.zeros_like(TOKENS)
    refs[:, 6] = answers
    return run(TOKENS, refs, rows, 6, allow, tmp_path, "t")


def test_guard_abstains_outside_its_rule_and_certifies_inside(tmp_path):
    rule = f"1\t2\t2\t1\t11\t0\t{SEP}\n"
    whole = verdict(tmp_path, rule, [0, 1])
    assert whole["nmiss"] == 0 and whole["relations"]["uncovered"] == [["1"]] and not whole["certified"]
    assert verdict(tmp_path, rule, [0])["certified"]
    assert verdict(tmp_path, f"1\t3\t7\t1\t11\t0\t{SEP}\n", [0])["nuncov"] == 1     # wrong block


def test_a_rule_covering_a_miss_is_rejected(tmp_path):
    result = verdict(tmp_path, f"1\t2\t2\t0\t{SEP}\t0\t{SEP}\n", [0, 1], answers=(21, 99))
    assert result["nmiss"] == 1 and not result["certified"]


def test_greedy_rules_never_cover_a_miss_and_reach_the_maximum():
    miss, real = np.zeros((5, 6) + (20,) * 4, bool), np.zeros((5, 6), bool)
    real[1, :2] = True
    miss[1, 0, 3, 4, 5, 6] = miss[1, 1, 3, 4, 7, 8] = True
    rules = greedy(miss, real)
    assert rules[-1][-1] == coverage(miss[real], 2).sum() < 2 * 160_000
    for phase, lo, hi, slots, cell, _ in rules:
        where = [slice(None)] * 4
        for s, w in zip(slots, cell):
            where[s] = w
        assert not miss[(phase, slice(lo - 2, hi - 1), *where)].any()
