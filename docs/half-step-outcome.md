# Outcome: the half-step rule for confident mistakes (pythia-1.4b)

Run once on 2026-12-21 under the [registered criteria](half-step-prereg.md) (`4685fab`; runner `1152e93`, tested only on made-up
answers beforehand). Counts are from an unmodified `dl/equiv.dl`. All results are `empirical` apart from the exact counts.

**Verdict: mixed.** At steps of 6 or more, `next = last + half the step` predicts **315 of 994** confident mistakes, **31.7%**.
All three pass conditions are missed. As registered, this line stops and no replacement rule is added.

| Pass condition | Needed | Got |
|---|---:|---:|
| Share of mistakes predicted | 50% | 31.7% |
| At least twice the best comparison rule ("add 2", 202) | 404 | 315 |
| At least 30% in every format | 30% | arrow 23.4% |

It is not a fail because it predicts over 25% and beats every comparison rule.

| Format | Mistakes | Predicted | Share |
|---|---:|---:|---:|
| and | 138 | 72 | 52.2% |
| one per line | 130 | 73 | 56.2% |
| arrow | 726 | 170 | 23.4% |

| Size of step | Mistakes | Predicted | Share | Commonest amount added instead of the step |
|---:|---:|---:|---:|---|
| 6 | 244 | 0 | 0% | 2 (150), 4 (64) |
| 8 | 194 | 109 | 56.2% | 4 (109), 2 (37) |
| 10 | 147 | 7 | 4.8% | 0 (83), 20 (20) |
| 12 | 150 | 53 | 35.3% | 6 (53), 4 (33) |
| 16 | 102 | 32 | 31.4% | 8 (32), 4 (21) |
| 20 | 157 | 114 | 72.6% | 10 (114), 0 (24) |

By length: 43 of 186 (4 terms), 113 of 335 (6 terms), 159 of 473 (8 terms).

Other comparison rules: add 10 and repeat the last term predict 124 each, twice the step 86, go back one term 4, and add 1 and
correct plus or minus 1 predict none. At steps 2 and 4, reported separately because the rule cannot be told apart from "add 1" or
"add 2" there, it predicts 931 of 1,023.

## How to read it

- **The earlier 54 of 55 was mostly the small steps.** At step 4 the rule is the same as "add 2", and at step 2 the same as
  "add 1". The warning in the criteria was justified.
- **The rule is wrong as stated.** At step 6 it never works: the host adds 2 or 4, never 3.
- **The mistakes are still far from random** (exploratory). The host tends to continue with another simple step, often half the
  true one where that is even. Only 7 of the
  994 mistakes add an odd number. These are observations after the fact, not rules we have tested.
- **Confident does not mean right here.** At steps of 6 or more the host is confident 4,641 times and wrong in 994 of them (21%);
  in the arrow format, 726 of 1,802 (40%). This weakens the worry in the earlier outcome that a confident host is simply correct.
- Nothing here says when a mistake happens.

Files: `reference/benchmarks/pythia1400m_half_step/` (all host answers and probabilities, and `report.json`).

```bash
python py/run_half_step.py collect OUT_DIR      # GPU, about 6 minutes
python py/run_half_step.py judge OUT_DIR
```
