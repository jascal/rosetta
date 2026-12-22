"""Exact mismatch counts of the one-rule template copy, over contexts where the host is confident.

Host confidence only defines the domain; the rule never sees it. Counts come from an unmodified dl/equiv.dl.
usage: certify_confident_copy.py HOST.npz OUT.json      (4 processes)
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from certificate import check

ROOT = Path(__file__).resolve().parents[1]
CUTOFFS = (0., .5, .7)
KEYS = ("ndomain", "nmiss", "nuncov", "nmissing", "ninvalid")


def verdict(tokens, answers):
    """tokens: [n, 5] last tokens of each context (all the rule reads)."""
    n = range(len(tokens))
    facts = {"tok": "".join(f"{i}\t{j}\t{t}\n" for i, row in zip(n, tokens.tolist()) for j, t in enumerate(row)),
             "ref": "".join(f"{i}\t{t}\n" for i, t in zip(n, answers.tolist())),
             "domain": "".join(f"{i}\n" for i in n)}
    result = check(ROOT / "dl/equiv.dl", ROOT / "dl/template_copy.dl", facts, {k: int for k in KEYS})
    if "error" in result:
        raise SystemExit(str(result)[:500])
    return {k: result[k] for k in KEYS} | {"certified": result["certified"]}


def one(job):
    host, last, cutoff = job
    z = np.load(host)
    keep = z["P"][:, last] >= cutoff
    if not keep.any():
        return None
    return {"last_position": last, "cutoff": cutoff} | verdict(z["X"][keep, last - 4:last + 1], z["A"][keep, last])


def main():
    host, out = sys.argv[1:]
    with ProcessPoolExecutor(4) as pool:
        rows = [r for r in pool.map(one, [(host, p, c) for c in CUTOFFS for p in range(5, 32)]) if r]
    z = np.load(host)
    keep = z["P"][:, 31] >= .7
    wrong = z["A"][keep, 31][:1000].copy()
    wrong[0] += 1
    control = verdict(z["X"][keep, 27:32][:1000], wrong)
    assert control["nmiss"] == 1 and not control["certified"]
    totals = {str(c): {k: sum(r[k] for r in rows if r["cutoff"] == c) for k in KEYS} for c in CUTOFFS}
    Path(out).write_text(json.dumps({"totals": totals, "corrupted_control": control, "checks": rows}, indent=1) + "\n")
    print(json.dumps(totals, indent=1))


if __name__ == "__main__":
    main()
