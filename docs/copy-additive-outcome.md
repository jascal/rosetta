# Outcome: inconclusive, because word pairs are too coarse

Run 2026-12-21 under the [preregistration](copy-additive-prereg.md), on the existing words only. Everything here is
`empirical`.

**Verdict: inconclusive, stopped at the reachability check.** Even a pair's actual mean logits, with no additivity assumed,
separate risky from safe pairs no better than the simple baseline. So this measure cannot judge the additive idea.

| AUC on held-out pairs | name to colour | colour to animal | animal to place | Error, overall |
|---|---:|---:|---:|---:|
| Actual mean logits (ceiling) | 0.970 | 0.954 | 0.900 | 0.059 |
| Baseline: the two words' miss rates | 0.932 | 0.954 | 0.924 | 0.063 |
| Additive word effects | 0.929 | 0.825 | 0.881 | 0.122 |

The ceiling's error had to be at most 0.021. **The fresh words were not run**, and remain unused. The registered attribution
of damage to one effect is not judged.

## What it shows

- **Pairs miss part of the cause.** Averaged over positions, a risky pair usually fails in few of its 400 contexts: 62% to
  95% of risky pairs, by step, fail in under 10% of them. The other two words in the block, which this analysis averages
  away, help decide the outcome.
- The additive model was below the baseline in all three steps. That is not a registered "not additive", because the check
  that would license it failed, but nothing here favours the idea.
- Among pairs missed in at least 10% of contexts, the additive model's AUC is 0.955, 0.873 and 0.977, against the baseline's
  0.952, 0.973 and 0.756. The gain in the last step rests on 3 to 6 pairs per position.
- The margin guard is not error-free on unseen pairs: 426 misses in all, 380 of them at three name-to-colour positions.

## Process notes

- The rerun reproduced every stored answer: 0 differences over 160,000 sequences at 13 positions.
- The experiment code was committed (`c955cd9`) with one of its tests failing, because a pipe hid the exit code. The failure
  was a wrong assumption in the test's synthetic data. The analysis code is unchanged since that commit; the test was
  replaced afterwards by one with a known cause.

```bash
python py/run_copy_additive.py reference/benchmarks/pythia14m_exhaustive_copy/host.npz OUT.json
```

[Full results](../reference/benchmarks/pythia14m_copy_additive/existing_words.json).
