# Round 1 criteria: composed steps

Written 2026-12-21, before any group 1 model was trained. The test models, finish line and exclusions are fixed in
[the levels document](generated-programs-levels.md). **Not run yet.**

**Method, frozen with this file:** `py/compose_program.py`, the same for all levels. It sees 4,000 sequences with the model's answers.
It searches chains of at most three steps, shortest first, trying every chain on 12 sequences and survivors on more. A learned value table
may come last, or just before a final merge with the token. The answer is written as Datalog, one clause per rule or fact.

**Run once:** 30 fresh models and 30 random-weight controls at each of levels 1, 2 and 3 (group 1).

**Prediction:** levels 1 and 2 nearly all recovered; level 3 about 90%. Development: 12 of 12, 40 of 40, 37 of 40; controls 0 of 92.

**Known gap:** a learned table in the middle of a chain, followed by anything but a merge. It caused all three development misses.

**Known advantage:** the author knows the generator, and most of its operations are single steps of the search language. To measure how
much this matters, three extra sets are run once and reported separately. **They count for nothing in the verdict.**

| Extra set (30 models each) | Question |
|---|---|
| Chains of 4 operations | does the method break beyond its three steps? |
| Chains of 5 operations | how far? |
| Two operations, one *unfamiliar* | what if the language lacks the operation? (window sums, second largest, second-closest larger) |

If a level is not settled as a success, the next round starts from its misses.
