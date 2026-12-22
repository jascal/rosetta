# Unlisted operations, round 2 criteria: a richer language, ordered by internal evidence

Written 2026-12-21, before batch 2 was opened. Finish line and exclusions: [the protocol](unlisted-operations-protocol.md). **Result:** [fail, 11 of 23](unlisted-operations-outcome.md).

**Idea.** Round 1 lacked ways to combine quantities. The new language (`py/rich_steps.py`, about 1.4 million steps per stream) has:

- *look*: like an attention head. A place compares a query feature (place, value, value as a place, pair with a neighbour and so on) with a
  key feature of every other place in a window, then reads, counts, sums, or keeps its own value only if there is a match;
- *scan*: a running value rebuilt place by place under a condition;
- *climb*: the longest chain of related values ending here;
- *blend*: the own value combined with a listed step's result.

**Internal states** decide the order in which listed first steps are tried: best encoded in some layer first. They never exclude anything, so
they save time but do not change what can be found. On batch 1 the true first step was usually among the first five of 392.

**Method, frozen with this file:** `py/recover_shortlisted.py`: the old search, then an unlisted step followed by a listed one, then the reverse.

**Run once:** 30 models and 30 random-weight controls from sealed batch 2.

**Development:** batch 1, now open: 29 of 29 recovered, across several runs while the search was being repaired. Controls: 0 of 5. This says little: the language was
extended after reading batch 1.

**Prediction:** 40% to 70%.
