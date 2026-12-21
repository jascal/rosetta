"""Propose a word-pair guard for copying on the exhaustive copy domain, and measure how it was earned.

A guard rule names a template phase, a range of blocks and the words of at most two slots; copying is allowed there.
Only rules with no host disagreement anywhere in their cell are eligible. They are ordered greedily by newly covered
contexts, so every prefix of the list is also error-free. This is an untrusted proposer: dl/equiv.dl decides.

usage: select_exhaustive_copy_guard.py HOST.npz OUT_DIR
"""
import heapq
import itertools
import json
from pathlib import Path
import sys

import numpy as np

PAIRS = [()] + [(s,) for s in range(4)] + list(itertools.combinations(range(4), 2))
BLOCKS = range(2, 8)


def load(path):
    """miss[phase, block-2, name, color, animal, place]; `real` marks (phase, block) pairs inside the 32 tokens."""
    data = np.load(path)
    x, a = data["X"], data["A"]
    words = [np.unique(x[:, 1 + s]) for s in range(4)]
    index = tuple(np.searchsorted(words[s], x[:, 1 + s]) for s in range(4))
    miss, real = np.zeros((5, 6, 20, 20, 20, 20), bool), np.zeros((5, 6), bool)
    for last in range(5, 32):
        phase, block = last % 5, last // 5 - 1
        real[phase, block] = True
        miss[phase, block][index] = a[:, last] != (x[:, last + 1] if last < 31 else x[:, 2])
    return miss, real, words, int(x[0, 0])


def pure(bad, slots):
    """Cells over `slots` with no True in bad[..., 20, 20, 20, 20]; keeps leading axes."""
    drop = tuple(bad.ndim - 4 + s for s in range(4) if s not in slots)
    return ~bad.any(axis=drop)


def coverage(bad, width):
    """Contexts covered by error-free cells over at most `width` slots, one position at a time."""
    covered = np.zeros_like(bad)
    for r in range(width + 1):
        for slots in itertools.combinations(range(4), r):
            shape = bad.shape[:-4] + tuple(20 if s in slots else 1 for s in range(4))
            covered |= pure(bad, slots).reshape(shape)
    return covered


def greedy(miss, real):
    covered = np.zeros_like(miss)
    heap = []
    for phase in range(5):
        blocks = np.flatnonzero(real[phase])
        for i, lo in enumerate(blocks):
            for hi in blocks[i:]:
                bad = miss[phase, lo:hi + 1].any(axis=0)
                for slots in PAIRS:
                    size = (hi - lo + 1) * 20 ** (4 - len(slots))
                    for cell in np.argwhere(pure(bad, slots)) if slots else ([()] if not bad.any() else []):
                        heap.append((-size, len(slots), phase, int(lo), int(hi), slots, tuple(map(int, cell))))
    heapq.heapify(heap)
    rules, total = [], 0
    while heap:
        gain, width, phase, lo, hi, slots, cell = heapq.heappop(heap)
        where = [slice(None)] * 4
        for s, w in zip(slots, cell):
            where[s] = w
        view = covered[(phase, slice(lo, hi + 1), *where)]
        now = view.size - int(np.count_nonzero(view))
        if not now:
            continue
        if now < -gain:
            heapq.heappush(heap, (-now, width, phase, lo, hi, slots, cell))
            continue
        view[...] = True
        total += now
        rules.append((phase, lo + 2, hi + 2, slots, cell, total))
    return rules


def main():
    miss, real, words, separator = load(sys.argv[1])
    out = Path(sys.argv[2])
    n = int(real.sum()) * 160_000
    rng = np.random.default_rng(0)
    bad = miss[real]                                                     # one row per last position
    report = {"contexts": n, "copy_matches": int(n - bad.sum()),
              "max_coverage_by_slots": {w: int(coverage(bad, w).sum()) for w in (0, 1, 2)}}
    shuffled = np.stack([rng.permutation(b.ravel()).reshape(b.shape) for b in bad])
    report["shuffled_misses_max_coverage"] = {w: int(coverage(shuffled, w).sum()) for w in (0, 1, 2)}
    report["learned_on_part"] = []
    for share in (.1, .25, .5, .75, .9):
        seen = rng.random((20,) * 4) < share
        for width in (1, 2):
            fires = coverage(bad & seen, width) & ~seen
            report["learned_on_part"].append({
                "share_seen": share, "slots": width, "unseen_fires": int(fires.sum()),
                "unseen_contexts": int((~seen).sum()) * len(bad), "unseen_errors": int((fires & bad).sum()),
                "copy_errors_unseen": int((bad & ~seen).sum())})
    rules = greedy(miss, real)
    assert rules[-1][-1] == report["max_coverage_by_slots"][2]
    # An unused slot is written as position 0, which always holds the separator, so no wildcard is needed.
    lines = []
    for phase, lo, hi, slots, cell, _ in rules:
        key = [(s + 1, int(words[s][w])) for s, w in zip(slots, cell)] + [(0, separator)] * (2 - len(slots))
        lines.append("\t".join(map(str, (phase, lo, hi, *key[0], *key[1]))))
    (out / "word_pair_guard.facts").write_text("\n".join(lines) + "\n")
    totals = [r[-1] for r in rules]
    report["rules"] = len(rules)
    report["curve"] = [[k, totals[k - 1]] for k in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 3000, 5000, len(rules))
                       if k <= len(rules)]
    report["rules_for_share"] = {s: int(np.searchsorted(totals, s * n)) + 1 for s in (.5, .6, .7, .8, .85, .9)
                                 if s * n <= totals[-1]}
    (out / "word_pair_guard.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
