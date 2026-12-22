# Outcome: one rule for number sequences (pythia-1.4b)

Run once on 2026-12-21 under the [registered criteria](number-sequence-prereg.md) (`68d4e62`; runner `b38b6ce`, tested only on
made-up answers beforehand). Counts are from an unmodified `dl/equiv.dl`.

**Verdict: mixed.** Where the host is confident, `next = 2 * last - previous` has 59 mismatches in 4,234 contexts, **1.39%**.
The limit was 1%. Step 4 also breaks its own limit, at 5.2% against 5%. As registered, no rule is added to rescue it.

| Contexts | Number | Mismatches | Rate |
|---|---:|---:|---:|
| **Confident (>= 0.5), step 1 excluded: deciding** | **4,234** | **59** | **1.39%** |
| All, step 1 excluded | 30,171 | 16,596 | 55.0% |
| Confident, step 1 only | 1,657 | 0 | 0%, `proved` on this domain |
| Top probability >= 0.7, step 1 excluded (description only) | 1,816 | 5 | 0.28% |
| Top probability >= 0.9, step 1 excluded (description only) | 138 | 0 | 0%, `proved` on this domain |

**86% of the contexts are left out** as not confident.

| Step | Confident | Mismatches | Rate |
|---:|---:|---:|---:|
| -1 | 1,531 | 0 | 0% |
| 2 | 924 | 20 | 2.2% |
| -2 | 696 | 1 | 0.1% |
| 10 | 195 | 0 | 0% |
| 5 | 186 | 0 | 0% |
| **4** | **155** | **8** | **5.2%** |
| -10 | 138 | 1 | 0.7% |
| -5 | 125 | 0 | 0% |
| *under 100, not judged:* -4 | 91 | 19 | 20.9% |
| the other ten together | 193 | 10 | 5.2% |

By length: 17 of 887 (4 terms), 15 of 1,441 (5 terms), 27 of 1,906 (6 terms).

**Comparisons on the same contexts.** `last + 1` misses 4,213 and repeating the last term misses all 4,234. A lookup on the
last two terms, learned from half the contexts, answers 1,606 of 2,121 and misses 22 of those (1.37%). So the rule is no more
accurate than a table where the table answers, but it needs no fitted entries and always answers.

## What the mismatches are (exploratory)

All 59 are numbers in the right direction with **too small a step**: +1 instead of +2 in all 20 step-2 misses, and 2 instead
of 4 in all 27 misses at steps 4 and -4. Some are reasonable readings of the text: ` 20, 16, 12, 8, 4,` gives 2, which also
continues 8, 4 by halving. The rest have no such excuse, for example ` 227, 229, 231, 233,` giving 234.

A closer tally after the outcome was recorded: at even steps, 54 of the 55 mismatches add **exactly half the step**. Whether that
holds on fresh formats has its own [criteria](half-step-prereg.md).

## How to read it

- One unfitted rule describes most confident answers on a task where the answer is not in the context. The match is about
  250 times looser than for copying (1.39% against 0.005%), and there is a systematic exception.
- Three quarters of the deciding contexts have steps of 2, -1 or -2. For larger steps the rate is 3.5% (38 of 1,083).
- **A limit of the whole approach.** In both tasks the rule is also the *correct answer*. A capable model is usually right
  when it is confident, so matching such a rule may show only that the task is easy for the model. The mismatches, where the
  model is confident and wrong, say more about the model itself.

Files: `reference/benchmarks/pythia1400m_number_sequence/` (all host answers and probabilities, and `report.json`).

```bash
python py/run_number_sequence.py collect HOST.npz          # GPU, 2.5 minutes
python py/run_number_sequence.py judge HOST.npz OUT.json
```
