# Outcome: do a model's internal states help recover its program?

**Verdict: "states help", but no advantage beyond the answers was shown.** On 30 fresh models trained on unrestricted five-operation programs, the search
recovered 17 when guided by the model's own internal states, 3 when guided by another model's, and 2 unguided. Guided only by the model's answers, it recovered 14.
On the 30 placeable models the counts are 26, 12, 10 and 24. All numbers are `empirical`.

So good guidance clearly helps, and most of it can be had without looking inside the model. [Criteria](internal-states-criteria.md), frozen in 447e74e before any
test model was trained; one round, each search judged once by `dl/equiv.dl`.

## Results

| Version | Primary set (of 30) | Placeable set (of 30) | Predicted, primary |
|---|---|---|---|
| own states | **17** | 26 | 15 to 23 |
| another model's states | 3 | 12 | 4 to 11 |
| unguided | 2 | 10 | 3 to 9 |
| *answers* (outside the finish line) | 14 | 24 | 13 to 22 |
| own states, random-weight controls | 0 | | 0 |

| Finish condition, primary set | Needed | Result |
|---|---|---|
| (a) own states | at least 12 | 17, met |
| (b) lead over the better of the other two | at least 7 | 14, met |
| (c) controls recovered | at most 1 | 0, met |
| Separate rule: lead over *answers* before claiming anything beyond them | at least 7 | 3, **not met** |

29 of the 30 primary models follow their program on at least 99.9% of cases, and all 30 placeable ones. The two comparison versions did slightly worse than predicted.

## What this shows

- **The lead comes from the guide, not only from the search.** Code and budget were identical. No model was recovered by *other* or *unguided* and missed by *own*,
  in either set.
- **Own states were never worse than the answers, and slightly better:** three more primary models (04, 14, 20) and two more placeable ones (27, 28), none the
  other way. That is too few to tell from chance (two-sided sign tests: 0.25 and 0.5). Whether states add something beyond the answers stays `open`.
- **The likely reason,** not tested: a useful intermediate result already explains part of the answers, so scoring candidates against the answers finds many of the
  same ones.

## Limits

- **Value tables in the middle defeat every version.** Eight primary programs have one where the search cannot put it: 0 of 8 for all versions. On the
  other 22, own recovers 17 and *answers* 14.
- **"Recovered" is not `proved`.** It means at most 0.1% mismatches on 160,000 unseen cases, not on all 10^8 inputs. The worst recovered model has 0.034%.
- Search budgets were chosen while looking at own states only, before the other versions were run. That may favour own.
- All models are of one kind: four layers, eight digits, trained on programs from our own generator. Nothing here says what
  would happen in a language model.
- The earlier 2 of 30 at five operations used different models and a smaller search, so it is not a like-for-like comparison.

## What follows

The single round is over, and this line of ever longer synthetic programs stops here. The case for a real language model is weaker than the verdict's name suggests:
a guide built from answers does nearly as well where the answers are rich (eight digits per sequence). States might matter more where answers say little; that is a
new question and would need its own criteria.

Files: `py/recover_long_programs.py`, `experiments/longer_programs/`, `reference/benchmarks/internal_states/` (programs, answers, every search result).
