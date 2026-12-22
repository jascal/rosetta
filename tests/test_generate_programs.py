"""The frozen generator: levels, exclusions and separation between groups."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from generate_programs import PROBE, execute, programs, single_token_share


def test_groups_are_distinct_and_programs_need_every_operation():
    seen = set()
    for group in (0, 1, 2):
        ps = programs(2, group, 40)
        assert ps == programs(2, group, 40)
        for p in ps:
            y = execute(p, PROBE)
            assert len(p) == 2 and 0 <= y.min() and y.max() <= 9 and single_token_share(PROBE, y) < .98
            assert y.tobytes() not in seen
            seen.add(y.tobytes())


def test_operations_by_hand():
    x = np.array([[3, 1, 4, 1, 5, 9, 2, 6]])
    assert execute([("extreme", "max", "before")], x).tolist() == [[3, 3, 4, 4, 5, 9, 9, 9]]
    assert execute([("nearest", "larger", "after", "closest")], x).tolist() == [[4, 4, 5, 5, 9, 9, 6, 6]]
    assert execute([("nearest", "larger", "after", "farthest")], x).tolist() == [[6, 6, 6, 6, 6, 9, 6, 6]]
    assert execute([("count related", "smaller", "before")], x).tolist() == [[0, 0, 2, 0, 4, 5, 2, 6]]
    assert execute([("move", "offset", -1), ("combine", "difference")], x).tolist() == [[0, 2, 3, 3, 4, 4, 7, 4]]
