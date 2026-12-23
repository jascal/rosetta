"""The stored checks behind docs/why-rules-stall-outcome.md give the published figures."""
import json
from pathlib import Path

import numpy as np

STORE = Path(__file__).resolve().parents[1] / "reference/benchmarks"
d = json.loads((STORE / "language_model_stall/results.json").read_text())
rules = json.loads((STORE / "language_model_states/results.json").read_text())["results"]["answers"]
rule = np.array([rules[f"task{i:02d}"]["agreement"] for i in range(60)])


def test_the_search_is_cleared():
    p = d["planted"].values()
    assert len(p) == 24 and sum(r["found_against_planted"] == 1 for r in p) == 23 and all(r["found"] > r["planted"] - .003 for r in p)
    assert round(100 * np.mean([r["found"] for r in d["budget"].values()]), 1) == 77.9 and round(100 * rule[::5].mean(), 1) == 77.8


def test_the_network_finds_more():
    assert [round(100 * np.mean([r[n] for r in d["learned"].values()]), 1) for n in ("1600", "4000", "9600")] == [83.7, 87.1, 89.3]
    assert all(r["9600"] > rule[int(i)] for i, r in d["learned"].items())


def test_reordering_changes_the_answers():
    before = np.load(STORE / "language_model_states/answers.npz")["answers"][:, 1600:1800]
    after = np.load(STORE / "language_model_stall/reordered.npz")["answers"]
    same = (after == before[:, None]).mean((1, 2, 3))
    assert round(100 * same.mean()) == 66 and round(100 * same.min()) == 27 and same.max() == 1 and (same < rule).sum() == 36
    assert round(100 * (after[:, 0] == after[:, 1]).mean()) == 73


def test_weighted_votes():
    published = {"rule": 73.6, "place vote": 73.9, "place and digit vote": 75.7, "any digit for any": 80.2}
    assert {k: round(100 * np.mean(v), 1) for k, v in d["vote"].items()} == published
    counts = {k: ((np.array(v) > rule + .002).sum(), (np.array(v) < rule - .002).sum()) for k, v in d["vote"].items() if k != "rule"}
    assert counts == {"place vote": (28, 22), "place and digit vote": (33, 16), "any digit for any": (45, 10)}
