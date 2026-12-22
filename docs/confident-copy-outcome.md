# Where the host is confident, one copy rule is enough

Recorded 2026-12-21. Exploratory: found by re-reading stored answers, not preregistered.

**Domain and host** are those of the [exhaustive copy study](exhaustive-copy-outcome.md): pythia-14m, float32 greedy answers,
160,000 sequences, last positions 5 to 31. **Rule:** output the token four places back (`dl/template_copy.dl`). It hard-codes
the template's five-token cycle, so it is not a general copying rule. **Confident** means the host's top probability reaches
a cutoff.

| Contexts | Number | Share | Mismatches | Status |
|---|---:|---:|---:|---|
| all | 4,320,000 | 100% | 179,702 | fails |
| top probability >= 0.5 | 2,628,204 | 60.8% | 143 | fails, with that exact count |
| top probability >= 0.7 | 1,777,244 | 41.1% | 0 | `proved` on this domain |

An unmodified `dl/equiv.dl` made the counts, one run per prefix length. A control with one wrong reference was rejected.
The 0.5 cutoff is the `equivalent-student` study's existing definition of "decisive". **0.7 was chosen after seeing the data.**

## How to read it

- 99.9% of plain copying's misses are where the host's top probability is below 0.5. The
  [word-pair guard](exhaustive-copy-outcome.md) spends 3,614 rules mostly on describing that region.
- **Low confidence is not always a near-tie.** The median miss has a gap of 0.52 logits between the top two tokens (3.12 for
  matches), but 34,756 misses (19%) have a gap of at least 1.
- Most misses (152,371) are in the first repetition, where the host is confident on 32% of contexts.
- **Confidence comes from the host.** It defines which contexts are judged. A Souffle-only program cannot see it, so this is
  not a rule for when to abstain, and the share of contexts left out must always be given.

## The same split on real text (`empirical`, exploratory)

The frozen 10x n-gram rules from the [natural-text study](natural-text-outcome.md), on wikitext **validation** contexts for
pythia-160m. The rules were selected on this split, so these figures flatter them.

| Host top probability | Share of contexts | Rule coverage | Disagreement |
|---|---:|---:|---:|
| any | 100% | 5.0% | 4.4% |
| >= 0.5 | 20.8% | 17.8% | 1.4% |
| >= 0.7 | 12.1% | 23.0% | 0.9% |
| >= 0.9 | 5.9% | 26.6% | 0.9% |

Rules do better where the host is confident, but still leave most of those contexts undecided.

## Reproduce

```bash
python py/certify_confident_copy.py reference/benchmarks/pythia14m_exhaustive_copy/host.npz OUT.json    # about 15 s
```

Verdicts: [confident_copy.json](../reference/benchmarks/pythia14m_exhaustive_copy/confident_copy.json). The real-text split
is in `experiments/confidence_split/`.
