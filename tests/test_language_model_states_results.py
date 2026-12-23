"""The stored results of the language-model-states study agree with the stored answers and with the published figures."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))
STORE = ROOT / "reference/benchmarks/language_model_states"
d = json.loads((STORE / "results.json").read_text())
R = d["results"]


def test_published_figures():
    assert d["summary"]["verdict"] == "not shown"
    mean = {v: round(100 * sum(r["agreement"] for r in rs.values()) / 60, 2) for v, rs in R.items()}
    assert mean == {"own": 73.17, "answers": 73.57, "both": 73.26, "other": 72.03, "none": 71.80}
    published = {("own", "answers"): (2, 15), ("own", "other"): (29, 7), ("own", "none"): (38, 8), ("both", "answers"): (3, 14)}
    for (a, b), count in published.items():
        lead = [R[a][n]["agreement"] - R[b][n]["agreement"] for n in R[a]]
        assert (sum(q > .002 for q in lead), sum(q < -.002 for q in lead)) == count
        stored = d["summary"]["comparisons"][f"{a} against {b}"]
        assert (stored["better"], stored["worse"]) == count


def test_agreement_is_the_checkers_count():
    for rs in R.values():
        assert len(rs) == 60
        for r in rs.values():
            c = r["counts"]
            assert c["ndomain"] == 6400 and c["ninvalid"] == 0
            assert r["agreement"] == pytest.approx(1 - (c["nmiss"] + c["nuncov"]) / 6400)


def test_a_sample_of_rules_replays_in_datalog():
    import compose_program as old

    z = np.load(STORE / "answers.npz")
    for version in ("own", "answers"):
        for name in ("task00", "task17", "task41"):
            r = R[version][name]
            c = old.judge((r["circuit"], z["x"][1600:], z["answers"][int(name[4:])][1600:]))
            assert c == r["counts"]
