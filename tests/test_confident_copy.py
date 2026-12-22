"""The template copy circuit under equiv.dl: exact counts and rejection of a wrong reference."""
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
from certify_confident_copy import verdict

pytestmark = pytest.mark.skipif(shutil.which("souffle") is None, reason="needs souffle")
TOKENS = np.array([[1, 2, 3, 4, 5], [2, 3, 4, 5, 1], [7, 7, 8, 9, 6]])


def test_counts():
    good = verdict(TOKENS, TOKENS[:, 0])
    assert good["certified"] and good["ndomain"] == 3 and good["nmiss"] == 0
    bad = verdict(TOKENS, np.array([1, 2, 8]))
    assert not bad["certified"] and bad["nmiss"] == 1 and bad["nuncov"] == 0
