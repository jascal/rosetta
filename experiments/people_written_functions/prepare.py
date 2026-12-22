"""Filter and shuffle the translated functions. Prints counts only. usage: prepare.py FUNCTIONS_FILE OUT_JSON"""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
from generate_programs import inputs


def load(path):
    spec = importlib.util.spec_from_file_location("functions", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def by_own_value(x, y):
    """Best share explained by a table from (place, own value) to output."""
    return np.mean([[np.bincount(y[x[:, p] == v, p], minlength=10).max() for v in range(10)] for p in range(8)]) * 10 / len(x)


if __name__ == "__main__":
    f, x = load(sys.argv[1]), inputs(20_000, np.random.default_rng(1))
    kept, outputs, trivial, repeated = [], [], 0, 0
    for name in sorted(f.FUNCTIONS):
        y = np.asarray(f.apply(name, x.copy()))
        assert y.shape == x.shape and y.min() >= 0 and y.max() <= 9
        if by_own_value(x, y) >= .995:
            trivial += 1
        elif any((y == z).mean() >= .995 for z in outputs):
            repeated += 1
        else:
            kept.append(name)
            outputs.append(y)
    order = np.random.default_rng(20261222).permutation(len(kept))
    Path(sys.argv[2]).write_text(json.dumps([kept[i] for i in order]) + "\n")
    print(f"{len(f.FUNCTIONS)} functions: {trivial} trivial here, {repeated} repeated, {len(kept)} kept, {len(kept) // 40} full batches")
