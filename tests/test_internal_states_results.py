"""The stored results of the internal-states study agree with the stored answers and with the published counts."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))
STORE = ROOT / "reference/benchmarks/internal_states"
d = json.loads((STORE / "results.json").read_text())


def test_published_counts():
    count = {s: {v: sum(r["verdict"] == "recovered" for r in rs.values()) for v, rs in vs.items()} for s, vs in d["results"].items()}
    assert count == d["summary"]["recovered_of_30"] == {"primary": {"own": 17, "other": 3, "none": 2, "answers": 14},
                                                        "placeable": {"own": 26, "other": 12, "none": 10, "answers": 24}, "controls": {"own": 0}}
    assert all(len(rs) == 30 for vs in d["results"].values() for rs in vs.values())
    assert d["summary"]["verdict"] == "states help" and not d["summary"]["shown_beyond_the_answers"]


def test_recovered_means_within_the_limits():
    for vs in d["results"].values():
        for rs in vs.values():
            for r in rs.values():
                c = r["counts"]
                if r["verdict"] == "recovered":
                    assert c["ndomain"] == 160_000 and c["nuncov"] <= .005 * 160_000 and c["nmiss"] <= .001 * (160_000 - c["nuncov"]) and r["clauses"] <= 100


def test_a_sample_of_circuits_replays_in_datalog():
    import compose_program as old

    z = np.load(STORE / "answers.npz")
    for s in ("primary", "placeable"):
        x, answers = z[f"{s}_x"], z[f"{s}_answers"]
        for name, r in [q for q in d["results"][s]["own"].items() if q[1]["verdict"] == "recovered"][:4]:
            part = old.judge((r["circuit"], x[-300:], answers[int(name[4:])][-300:]))
            assert part["ndomain"] == 2400 and part["nmiss"] <= 5 and part["nuncov"] == 0
