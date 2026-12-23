"""The stored pilot gives the figures in docs/additive-contributions-pilot.md."""
import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parents[1] / "reference/benchmarks/additive_contributions/pilot.json").read_text())


def test_published_figures():
    published = {"suffix 8": (43.8, 75.9, 5.4), "weighted triples 8": (32.3, 64.8, 2.0), "weighted pairs 8": (24.2, 50.7, .4), "pairs 8": (8.8, 22.6, 0),
                 "suffix 3": (28.9, 61.0, 1.9), "suffix 2": (23.6, 50.2, .2)}
    for name, figures in published.items():
        assert tuple(round(100 * d[name][k], 1) for k in ("agreement", "agreement_when_sure", "coverage")) == figures
