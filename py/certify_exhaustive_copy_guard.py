"""Certify the word-pair copy guard on the exhaustive copy domain, one prefix length per run.

Pass 1 runs dl/equiv.dl over all 160,000 sequences: it must find no mismatch, and its `uncovered` relation defines the
firing domain. Pass 2 is the certificate: the same unmodified verifier over exactly that firing domain.

usage: certify_exhaustive_copy_guard.py HOST.npz GUARD.facts LAST_POSITION EVIDENCE_DIR
"""
import json
from pathlib import Path
import sys

import numpy as np

from certificate import check
from certify_exhaustive_copy import DL

COUNTS = {k: int for k in ("ndomain", "nmiss", "nuncov", "nmissing", "ninvalid")}


def run(tokens, answers, rows, last, allow, evidence, name):
    circuit = evidence / "circuit.dl"
    circuit.write_text((DL / "exhaustive_copy_word_pair.dl").read_text().replace(
        '#include "copy_core.dl"', (DL / "copy_core.dl").read_text()))
    facts = {
        "tok": "".join(f"{i}\t{p}\t{t}\n" for i, row in zip(rows, tokens[rows, : last + 1].tolist())
                       for p, t in enumerate(row)),
        "ref": "".join(f"{i}\t{t}\n" for i, t in zip(rows, answers[rows, last].tolist())),
        "domain": "".join(f"{i}\n" for i in rows), "allow": allow}
    return check(DL / "equiv.dl", circuit, facts, COUNTS, evidence_dir=evidence / name,
                 provenance={"host": "EleutherAI/pythia-14m float32", "last_position": last, "pass": name})


def main():
    data = np.load(sys.argv[1])
    tokens, answers = data["X"], data["A"]
    allow, last, evidence = Path(sys.argv[2]).read_text(), int(sys.argv[3]), Path(sys.argv[4])
    evidence.mkdir(parents=True, exist_ok=True)
    everything = list(range(len(tokens)))
    assert len(everything) == 160_000
    whole = run(tokens, answers, everything, last, allow, evidence, "whole")
    if "error" in whole:
        raise SystemExit(whole["error"])
    abstained = {int(r[0]) for r in whole["relations"]["uncovered"]}
    fired = [i for i in everything if i not in abstained]
    report = {"last_position": last, "fired": len(fired), "whole_nmiss": whole["nmiss"], "certified": False}
    if fired:
        result = run(tokens, answers, fired, last, allow, evidence, "firing")
        report.update({k: result.get(k) for k in ("certified", "error", *COUNTS)})
        report["sha256"] = json.loads((Path(result["evidence"]) / "certificate.json").read_text())["sha256"]
    print(json.dumps(report))


if __name__ == "__main__":
    main()
