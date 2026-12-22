"""The feature definitions in Datalog and Python agree, and the search recovers planted rules but not noise."""
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from learn_feature_table import circuit, features, grade, run, verify

pytestmark = pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
RNG = np.random.default_rng(0)
X = RNG.integers(0, 3, (12, 6))


@pytest.mark.parametrize("name", list(features(X, 3)))
def test_datalog_feature_equals_python(tmp_path, name):
    feats = features(X, 3)
    v = feats[name][0]
    path = tmp_path / "c.dl"
    path.write_text(circuit(feats, (name,)))
    table = {(int(u),): int(u) + 5 for u in np.unique(v)}
    got = verify((path, X, v + 5, np.ones(X.shape, bool), table))
    assert got == {"ndomain": X.size, "nmiss": 0, "nuncov": 0, "nmissing": 0, "ninvalid": 0}


def _host(path, answer, x):
    np.savez(path, x=x, answer=answer, prob=np.ones(x.shape), symbols=3, all_inputs=False)
    return run(path)


def test_recovers_a_planted_rule_and_rejects_noise(tmp_path):
    x = RNG.integers(0, 3, (3000, 6))
    count = (x == 2).sum(1, keepdims=True) * np.ones((1, 6), int)                 # two features: current token, count of 2
    planted = _host(tmp_path / "a.npz", count * (x == 1), x)
    assert planted["verdict"] == "complete" and planted["rows"] <= 40
    assert _host(tmp_path / "b.npz", RNG.integers(0, 3, x.shape), x)["verdict"] == "no"


def test_grade():
    assert grade(.995, .001, 100) == "complete" and grade(.994, 0, 5) == "partial"
    assert grade(.24, 0, 5) == grade(1, .0011, 5) == grade(1, 0, 101) == "no"
