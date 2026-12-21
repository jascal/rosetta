# Exhaustive copy domain: first results

Recorded 2026-12-21. Exploratory: the rules were chosen after seeing the host's answers. That does not weaken an
exhaustive check over a stated domain, but it gives no evidence outside that domain.

**Domain.** The finite copy template of the `equivalent-student` study: ` |` then a name, colour, animal and place, 20
words per slot, repeated to 32 tokens. That is 160,000 sequences, checked at every prefix length. **Host:**
EleutherAI/pythia-14m, float32 greedy answers. Every prefix counts, including those where the host is unsure.

## Certified copy at the separator

Copy the successor of the most recent match for the current suffix. The guard reads tokens only.

| Rule | Fires on | Mismatches | Status |
|---|---:|---:|---|
| 1: current token is ` \|`, suffix match >= 11 | 640,000 | 0 | `proved` at its four firing lengths |
| 2: copied token is ` \|`, suffix match >= 10 | 640,000 | 2 | **fails** at last positions 24 and 29; `proved` at 14 and 19 |

- `proved` means a clean, unmodified `dl/equiv.dl` against the recorded float32 answers, one run per prefix length.
  Both rules were run at all 32 lengths; elsewhere they abstain.
- Both rule-2 failures come from one sequence, number 100261, where the host answers `.` instead of ` |`.
- A control with one corrupted reference was rejected.
- `empirical`: the references do not hinge on rounding at the exact positions. Their smallest margin is 0.63; the largest
  float32/float64 margin difference on 2,323 sequences was 0.0044. Near-ties elsewhere do flip (42 answers).

## What plain copying leaves (`empirical`)

Over last positions 5 to 31 (4,320,000 contexts), copying matches the host on 4,140,298 (95.8%).

- Accuracy rises with repetition but levels off when copying the colour word: 82.4% in block 2 and 98.2% in block 7.
- The misses did not compress. Exact exception rules keyed on slot words need about one rule per 1 to 2 misses from
  block 3 onwards. That is a fact about this rule language, not a proof that no short description exists.
- Abstaining on listed words or word pairs would leave zero-error copying on 3,035,752 contexts (70.3%, one-slot guards)
  or 3,952,058 (91.5%, up to two slots). These guards are read off the answers and are **not** certified.

## Reproduce

```bash
python py/sweep_exhaustive_copy.py host.npz ../student-lab/lm/fdom_C_len32.pt   # GPU, about 1 minute
python py/certify_exhaustive_copy.py reference/benchmarks/pythia14m_exhaustive_copy/host.npz 1 15 EVIDENCE_DIR
```

[Verdicts and evidence hashes](../reference/benchmarks/pythia14m_exhaustive_copy/certificates.json). The evidence itself is
2.5 GB of token facts, so it is regenerated from the stored host answers, not retained.
