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
