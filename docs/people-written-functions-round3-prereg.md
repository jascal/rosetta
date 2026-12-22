# Functions written by people, round 3 criteria: dependent steps and computed places

Written 2026-12-22, before batch 3 was opened. Finish line and exclusions: [the protocol](people-written-functions-protocol.md). **Result: [success, 31 of 32](people-written-functions-outcome.md#round-3-dependent-steps-and-computed-places-success-31-of-32-97).**

**Diagnosis.** Of round 2's 11 misses, 10 were functions the language could not say; the eleventh model had not learned its function. Everything the language could say, and the model had learned,
was found. So this round widens the language (`py/list_programs.py`) and leaves the search order mostly alone.

**New, in general terms:**

- *dependent steps*: an edit, then any step on its result that still sees the list before the edit and knows how many elements are left;
- *edits at computed places*: keep, remove, turn round, exchange, move, insert or overwrite, with places read from the list, even through another place, and places past the end meaning the end;
- *runs and ranges*: each element becomes a run whose length is computed; a range from one computed number to another;
- *two tests joined* by "and" or "or" when choosing which elements to keep;
- *repairs*: a test and a simple view explain most places, and any searched stream may explain the others.

**Method, frozen with this file:** `py/recover_list_programs.py`: round 2's first stage with the new steps and repairs; then 31 edits, each followed by any one step; then round 2's last
stage, also with the new steps.

**Development, all on opened material:**

| | round 2 method | now |
|---|---|---|
| batch 1 models recovered, of 32 | not all measured | 31 |
| batch 2 misses recovered, of the 10 whose model had learned its function | 0 | 10 |
| batch 2 recovered models searched again (every third) | 8 | 8 |
| random-weight controls recovered | 0 of 30 | 0 of 4 searched |
| practice 1, functions covered | 55 of 60 | 59 of 60 |
| practice 2 (only the count was looked at) | 55 of 60 | 57 of 60 |

Coverage was measured just before one last addition (places past the end mean the end), which was made for a batch 2 function.
These numbers describe functions the method was built on. Round 2 showed how far that can be from new ones: practice 2 suggested 55 of 60, and new functions gave 64%.

**Known before, batch 3:** 897 earlier operations; 3 of 40 functions equal one of them (`reference/benchmarks/people_written_functions/round3_known_before.json`).

**Run once:** 40 models and 30 random-weight controls. A search that dies for lack of memory before giving a verdict is restarted unchanged.

**Prediction:** 68% to 88%.
