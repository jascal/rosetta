"""Every feature agrees between Datalog and Python; pointer rules are recovered; noise is not."""
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from learn_sequence_program import circuit, features, run, verify

pytestmark = pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
RNG = np.random.default_rng(0)
X = RNG.integers(0, 7, (10, 6))
NAMES = [(k, o) for o in (True, False) for k in features(X, 7, o) if o or k not in features(X, 7, True)]


def test_datalog_features_equal_python(tmp_path):
    for i, (name, ordered) in enumerate(NAMES):
        feats = features(X, 7, ordered)
        v = feats[name][0]
        path = tmp_path / f"{i}.dl"
        path.write_text(circuit({"kind": "table", "features": (name,), "table": {(int(u),): int(u) + 5 for u in np.unique(v)}}, feats, 7))
        assert verify((path, X, v + 5, np.ones(X.shape, bool))) == {"ndomain": X.size, "nmiss": 0, "nuncov": 0, "nmissing": 0, "ninvalid": 0}, name


def _host(path, x, answer):
    np.savez(path, x=x, answer=answer, prob=np.ones(x.shape), symbols=11, ordered=True)
    return run(path)


def test_pointer_rules_and_noise(tmp_path):
    x = RNG.integers(0, 11, (6000, 7))
    late = np.arange(7) >= 3
    half = _host(tmp_path / "a.npz", x, np.where(late, x[:, ::-1], x))
    assert half["verdict"] == "complete" and half["program"]["kind"] == "pointer" and half["rows"] <= 18
    top = _host(tmp_path / "b.npz", x, np.where(late, 0, np.maximum.accumulate(x, 1)))
    assert top["verdict"] == "complete" and top["counts"]["nmiss"] == 0
    assert _host(tmp_path / "c.npz", x, RNG.integers(0, 5, x.shape))["verdict"] == "no"
