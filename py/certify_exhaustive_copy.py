"""Certify a copy rule against pythia-14m on EVERY sequence of a 160,000-sequence copy domain.

The domain is the finite template of the equivalent-student study: ` |` + name colour animal place, 20 words per
slot, repeated to 32 tokens. A context is a prefix of a sequence. Each run checks one prefix length exhaustively
with the unmodified dl/equiv.dl; Python only stages facts. References are the host's float32 greedy answers.

usage: certify_exhaustive_copy.py HOST.npz RULE LAST_POSITION EVIDENCE_DIR
"""
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

from certificate import check

DL = Path(__file__).resolve().parents[1] / "dl"


def circuit(path):
    """One self-contained file, so the retained evidence replays without the repository."""
    core = (DL / "copy_core.dl").read_text()
    text = (DL / "exhaustive_copy_separator.dl").read_text().replace('#include "copy_core.dl"', core)
    assert not re.search(r"^#include", text, re.M)
    path.write_text(text)
    return path


def main():
    host, rule, last, evidence = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    data = np.load(host)
    tokens, answers = data["X"], data["A"]
    n = len(tokens)
    assert n == 160_000 and len(np.unique(tokens[:, 1:5], axis=0)) == n
    evidence.mkdir(parents=True, exist_ok=True)
    start = time.time()
    facts = {
        "tok": "".join(f"{i}\t{p}\t{t}\n" for i, row in enumerate(tokens[:, : last + 1].tolist())
                       for p, t in enumerate(row)),
        "ref": "".join(f"{i}\t{t}\n" for i, t in enumerate(answers[:, last].tolist())),
        "domain": "".join(f"{i}\n" for i in range(n)),
        "rule": f"{rule}\n",
        "separator": f"{tokens[0, 0]}\n",
    }
    result = check(DL / "equiv.dl", circuit(evidence / f"circuit-r{rule}.dl"), facts,
                   {k: int for k in ("ndomain", "nmiss", "nuncov", "nmissing", "ninvalid")},
                   evidence_dir=evidence, provenance={"host": "EleutherAI/pythia-14m float32", "last_position": last,
                                                      "rule": rule})
    mismatch = result.pop("relations", {}).get("mismatch", [])
    print(json.dumps({"rule": rule, "last_position": last, **result, "mismatch": mismatch[:5],
                      "seconds": round(time.time() - start, 1)}))


if __name__ == "__main__":
    main()
