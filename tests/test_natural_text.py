"""Rule tables, longest-match prediction and the Souffle circuit agree on synthetic text."""
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from run_natural_text import ROOT, interval, predict, score, table

RNG = np.random.default_rng(0)
X = RNG.integers(0, 6, (60, 24)).astype(np.int32)
A = np.where(RNG.random(X.shape) < .05, 9, (X + np.roll(X, 1, 1)) % 6).astype(np.int32)      # needs two tokens


def _brute(x, a, k):
    seen = {}
    for row, ans in zip(x.tolist(), a.tolist()):
        for p in range(k - 1, len(row)):
            seen.setdefault(tuple(row[p - k + 1:p + 1]), []).append(ans[p])
    return {s: (max(v.count(t) for t in v), len(v)) for s, v in seen.items()}


@pytest.mark.parametrize("k", [1, 2, 3])
def test_table_matches_a_direct_count(k):
    _, answers, support, share, tokens = table(X, A, k)
    direct = _brute(X, A, k)
    got = {tuple(t): (round(s * d), s) for t, s, d in zip(tokens.tolist(), support.tolist(), share.tolist())}
    assert got == {s: v for s, v in direct.items() if v[1] >= 3 and v[0] / v[1] >= .8}


@pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
def test_souffle_counts_equal_the_python_prediction():
    tabs = [table(X[:40], A[:40], k) for k in range(1, 6)]
    x, a = X[40:], A[40:]
    p, rules = predict(tabs, x, 5, .85)
    assert rules and (p >= 0).any() and ((p >= 0) & (p != a)).any()
    extra = {f"rule{k}": "".join("\t".join(map(str, r)) + "\n" for r in
             np.column_stack([t[4], t[1]])[(t[2] >= 5) & (t[3] >= .85)].tolist()) for k, t in enumerate(tabs, 1)}
    got = score(x, a, np.arange(len(x)) // 4, ROOT / "dl/natural_text_ngram.dl", extra, 5, 7)
    assert (got["fired"], got["mismatches"]) == (int((p >= 0).sum()), int(((p >= 0) & (p != a)).sum()))


def test_interval_resamples_articles():
    cover, rate = interval(np.array([5, 5, 5, 5]), np.array([0, 0, 1, 1]), np.full(4, 10), np.array([0, 0, 1, 1]))
    assert cover == [.5, .5] and rate[0] == 0 and rate[1] == .2
