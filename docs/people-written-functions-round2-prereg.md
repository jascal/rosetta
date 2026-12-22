# Functions written by people, round 2 criteria: edit lists, and assemble

Written 2026-12-22, before batch 2 was opened. Finish line and exclusions: [the protocol](people-written-functions-protocol.md). **Result: [fail, 24 of 35](people-written-functions-outcome.md#round-2-list-edits-and-an-assembler-fail-24-of-35-69).**

**Idea.** Round 1's language describes each output place by one rule. People's functions often *edit a list*. New in `py/list_edits.py`:

- keep the elements that pass a test, close the gaps, and report their values, places or counts; or move them to the front;
- let each element become none, one or two;
- keep, remove, turn round or shift a slice whose ends are computed from the list;
- summarise the elements that pass, products included; read at a computed place; choose between two versions of the list;
- an *assembler*: every candidate is also scored on which places, and which whole sequences, it gets right. Up to four candidates are then joined
  by place, or two by a test on the list.

About 20 million candidates per stream, before removing duplicates.

**Method, frozen with this file:** `py/recover_lists.py`: the old search, one new step followed by at most one listed step, then a first step (listed, or one of
15 simple edits) followed by one new step. The first 60 first steps are tried in the order given by the model's internal states.

**Coverage without training a model.** Two practice sets of 60 list functions by separate agents, told to invent their own:

| set | covered when first measured | now | use |
|---|---|---|---|
| batch 1 (open) | 34 of 40 | 37 of 40 | read and fitted |
| practice 1 | 42 of 60 | 55 of 60 | read and fitted |
| practice 2 | 54 of 60 | 55 of 60 | only the count was looked at |

**Development on models:** 13 of the 15 models round 1 missed are now recovered. Of its 17 recovered models, four were searched again and all are still
recovered (three of these checks came before the last repairs to the assembler). Two random-weight controls were searched and missed. The repairs: pieces are scored again on 500
learning sequences before joining, and each place gets its own candidates.

**Known before, batch 2:** 865 earlier operations; 8 of 40 functions equal one of them (the new practice sets are closer to this source). Flags per model: `reference/benchmarks/people_written_functions/round2_known_before.json`.

**Run once:** 40 models and 30 random-weight controls. A search that dies for lack of memory before giving a verdict is restarted unchanged.

**Prediction:** 65% to 85%.
