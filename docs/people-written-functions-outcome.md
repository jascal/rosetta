# Outcome: functions written by people

Rounds under the [protocol](people-written-functions-protocol.md), newest last. Results and opened batches: `reference/benchmarks/people_written_functions/`.

## Round 1: last study's method, unchanged. Fail, 17 of 32 (53%)

Eight of 40 models were left out because the old method recovers them. Of the other 32, 17 were recovered (needed: 70%), and none of 30 controls.
None of the 40 functions equals an operation used in earlier development, so nothing here can have been fitted. The prediction was 35% to 65%.

This is the fairest reading so far of how the method does on functions from outside: about half, compared with 93% on operations that a language model wrote.

All 40 models had learned their functions (at least 99.9% of cases), so the misses are the method's. Most of the 15 are ways of *editing a list* that
the language cannot say:

| Missing ability | Examples |
|---|---|
| a different rule at different places | insert a 4 as element 7; replace the middle by its sum |
| keep some elements, close the gaps, and report something other than the value | the places of the elements equal to the first |
| choose between two whole-list edits by a test | swap elements 1 and 4 if elements 2 and 3 are equal, else 2 and 3 |
| read at a computed place, off by one | only element N, where N is the last element |
| multiply selected elements | product of the elements divisible by 4 |

## Round 2: list edits and an assembler. Fail, 24 of 35 (69%)

[Criteria and method](people-written-functions-round2-prereg.md), frozen in `acadd0c`. Needed: 70% overall, and 70% among functions not known before.

| | left out | remaining | recovered |
|---|---|---|---|
| all models | 5 | 35 | 24 (69%) |
| not known before | 4 | 28 | 18 (64%) |
| known before | 1 | 7 | 6 |
| random-weight controls | 0 | 30 | 0 |

One more recovered model would have met the overall line but not the second one, which needed 20 of 28. The prediction was 65% to 85%.

The method did better than round 1's (53%), but the batches differ and round 1's method was not run on this one, so the gain is not measured on equal terms.
The gap to development is plain: 13 of 15 misses repaired on the batch it was designed on, 64% on new functions.

The 11 misses:

| Kind | Functions |
|---|---|
| the model never learned its function (90% of cases right), so there is little to recover | sum of elements |
| expand each element to a varying length | count from 1 to each element |
| a run between two computed values | count from the smallest element to the largest |
| a test involving a neighbour or two reference elements, then close the gaps | keep elements followed by an even number; keep elements between the first two |
| two dependent steps, then an edit | unique elements with the last inserted at index M; cumulative sum of the unique elements; repetitions in order of first appearance |
| two computed reads in a row, or computed slice ends with an offset | element M where M = element N and N = element 1; elements M + 2 to N + 2 |
| replace by a value computed from two summaries | largest and smallest replaced by their difference |

The model that did not learn its function stays in the count: the protocol has no exclusion for it.
