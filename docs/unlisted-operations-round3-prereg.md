# Unlisted operations, round 3 criteria: search small expressions

Written 2026-12-22, before batch 3 was opened. Finish line and exclusions: [the protocol](unlisted-operations-protocol.md). **Result:** [success, 25 of 27](unlisted-operations-outcome.md).

**Idea.** Rounds 1 and 2 listed whole steps. This round builds steps from parts. `py/expressions.py` composes quantities (values, places,
running totals, ranks, last seen places, running values with a memory) by arithmetic, comparison, choice, and attention with *computed* queries
and keys. `py/derived_steps.py` adds structured families (matching, ordering, gathering, digits, fixed rearrangements). Together with the
earlier languages this gives about 10 million candidates per stream, before removing duplicates.

**Practice sets.** Four sets of 60 kinds each, written by separate agents who saw neither the method, the sealed file nor each other's
sets (`experiments/unlisted_operations/practice/`). `coverage.py` asks which kinds the language can say as a single step; no model is trained.

| set | kinds fully covered when first measured | after widening the language |
|---|---|---|
| 1 | 20 of 60 | 57 of 60 |
| 2 | 46 of 60 | 59 of 60 |
| 3 | 42 of 60 | 59 of 60 |
| 4 | 51 of 60 | 56 of 60 |

Only the first column says anything about new operations, and each number is for the language of that moment. The last column was fitted, and the
sets' last measurement was not always repeated after later additions. The practice authors are the same kind of agent as the author of the
sealed file, so the sets may resemble it more than operations from elsewhere would.

**Method, frozen with this file:** `py/recover_expressions.py`: the old search, an unlisted step followed by a listed one, then the reverse, with
the first 100 listed first steps in the order given by the internal states. Every control now has its own weights beside it
(`split_weights.py`), so controls are searched in the same way as models.

**Run once:** 30 models and 30 random-weight controls from sealed batch 3. A search that dies for lack of memory before giving a verdict is
restarted unchanged.

**Development:** batch 2, already open and used while designing this round: 23 of 23 remaining models recovered (11 of 23 when it was judged). One
control was searched and missed. Batch 1 was not rerun in full; the one model reached was recovered.

**Prediction:** 65% to 85%.

**This round is decisive.** Rounds 1 and 2 failed, so a third result under 70% ends the study.
