"""Run D stage 2: the registered layer set is derived in Datalog and checked.

The stage-2 plan may only use the layers the preregistered rule selects: the
sweep layers that flipped a copy answer, the single layer with the largest
mean |dlogit|, and 7, 15 and 23. A proposal that adds a layer the rule does not
select, or drops one it does, must invalidate the plan.
"""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))

from certificate import check
from native_trace import DL

pytestmark = pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")

LAYERS = [0, 1, 2, 3]
WIDTH = 3
SWEEP_FLIP = ["0", "3"]
SWEEP_MEAN = [("0", "6.0"), ("1", "1.0"), ("2", "2.0"), ("3", "4.0")]
WRITEBACK = [1, 2]


def _facts(full_arm):
    return {
        "row": "0\t0\n1\t0\n",
        "layer": "".join(f"{l}\t{WIDTH}\n" for l in LAYERS),
        "neuron": "".join(f"{l}\t{n}\n" for l in LAYERS for n in range(WIDTH)),
        "sweep_flip": "".join(f"{l}\n" for l in SWEEP_FLIP),
        "sweep_mean": "".join(f"{l}\t{m}\n" for l, m in SWEEP_MEAN),
        "writeback": "".join(f"{l}\n" for l in WRITEBACK),
        "full_arm": "".join(f"{l}\n" for l in full_arm),
    }


def _plan(full_arm):
    return check(DL / "mlp_ablation_stage2_plan.dl", DL / "mlp_ablation_stage2_plan.dl",
                 _facts(full_arm), {})


def test_the_registered_set_is_derived_and_checked():
    # {0, 3} (flipped) ∪ {0} (largest mean |dlogit|) ∪ {1, 2} (write-back).
    result = _plan([0, 1, 2, 3])
    assert result["certified"], result.get("error")
    assert result["relations"]["invalid"] == []
    assert result["relations"]["registered"] == [["4"]]
    # A layer the rule does not select invalidates the plan.
    assert not _plan([0, 1, 2, 3, 4])["certified"]
    # A selected layer that is missing invalidates the plan too.
    assert not _plan([0, 1, 2])["certified"]


def test_the_tie_on_the_mean_goes_to_the_lower_layer():
    facts = _facts([0, 1, 2, 3])
    facts["sweep_mean"] = "0\t6.0\n1\t6.0\n2\t2.0\n3\t4.0\n"
    result = check(DL / "mlp_ablation_stage2_plan.dl", DL / "mlp_ablation_stage2_plan.dl",
                   facts, {})
    assert result["certified"], result.get("error")
    assert result["relations"]["argmax_layer"] == [["0"]]


def test_a_gap_in_the_neuron_universe_invalidates_the_plan():
    facts = _facts([0, 1, 2, 3])
    facts["neuron"] = "".join(f"{l}\t{n}\n" for l in LAYERS for n in range(WIDTH)
                              if not (l == 1 and n == 0))
    result = check(DL / "mlp_ablation_stage2_plan.dl", DL / "mlp_ablation_stage2_plan.dl",
                   facts, {})
    assert not result["certified"]
