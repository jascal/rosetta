"""Analysis and verdict of docs/copy-additive-prereg.md on synthetic logits, without a model."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from run_copy_additive import COL, FOLD, ROW, analyse, auc, verdict


def _logits(interaction, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 1, (20, 40))[ROW] + rng.normal(0, .3, (20, 40))[COL]
    y[np.arange(400), COL] += 4                                      # copying signal
    return y + interaction * rng.normal(0, 1, (400, 40))


def _run(y):
    other = y.copy()
    other[np.arange(400), COL] = -np.inf
    margin = y[np.arange(400), COL] - other.max(1)
    misses = np.where(margin < np.quantile(margin, .15), 5, 0)
    return analyse(y, np.ones_like(y, bool), np.arange(20), misses)[0]


def test_auc_counts_ties_as_half():
    assert auc(np.array([1., 2., 2., 3.]), np.array([False, False, True, True])) == .875


def test_folds_keep_sixteen_training_pairs_per_word():
    for f in range(5):
        assert (np.bincount(ROW[FOLD != f]) == 16).all() and (np.bincount(COL[FOLD != f]) == 16).all()


def test_additive_logits_are_recovered_on_held_out_pairs():
    result = _run(_logits(0))
    assert result["auc"] == 1 and result["ceiling_auc"] == 1
    assert abs(sum(result["shares"]) - 1) < 1e-9
    assert result["guard_misses"] <= 10     # at most two borderline unseen pairs, 5 misses each


def test_damage_is_credited_to_the_effect_that_causes_it():
    rng = np.random.default_rng(1)
    for term, side in ((1, ROW), (4, COL)):
        y = np.zeros((400, 40))
        y[np.arange(400), COL] = 4
        effect = np.zeros((20, 40))
        if term == 1:                       # the current word lifts one rival by a varying amount
            effect[np.arange(20), 20 + np.arange(20)] = np.linspace(0, 8, 20)
        else:                               # the copied word suppresses itself by a varying amount
            effect[np.arange(20), np.arange(20)] = -np.linspace(0, 8, 20)
        shares = _run(y + effect[side] + rng.normal(0, 1e-3, y.shape))["shares"]
        assert np.argmax(shares) == term and shares[term] > .8


def test_pure_interaction_is_not_predicted():
    result = _run(_logits(3))
    assert result["ceiling_auc"] == 1 and result["auc"] < .9


def _positions(value, ceiling=.999, base=.93):
    r = {"risky": 50, "auc": value, "ceiling_auc": ceiling, "baseline_auc": base, "shares": [0, .7, .1, .1, .1]}
    return {p: r for p in (11, 12, 13, 16, 17, 18)}


def test_verdict_table():
    good = verdict(_positions(.98))
    assert good["verdict"] == "additive" and good["rival_push_supported"]
    assert verdict(_positions(.95))["verdict"] == "partial"
    assert verdict(_positions(.92))["verdict"] == "not additive"
    assert verdict(_positions(.98, ceiling=.97))["verdict"].startswith("inconclusive")
