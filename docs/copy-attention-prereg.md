# Preregistration: when copying fails, does attention look in the wrong place or send too weak a signal?

Registered 2026-12-21, before any attention pattern, value or intervention was computed on this domain. `open` until run.

**Setting.** pythia-14m on the [exhaustive copy domain](exhaustive-copy-outcome.md), existing 80 words only. The 80 fresh
words of the [weights test](copy-word-weights-prereg.md) stay unused. Steps: name to colour, colour to animal, animal to
place, over blocks 3 to 7. The host fails to copy in 27,326 of these contexts (18,122 / 3,801 / 5,403 by step).

**Already seen:** all host answers and margins; that five copied words cause 69% of these misses; and donor counts.

## Intervention

Each missed context (the recipient) gets a **donor**: a context with the same last position and the same word to copy, but a
different current word, that the host copies correctly. The right answer is therefore identical. Donors are drawn uniformly at
random (seeds 0, 1, 2) and all rates are averaged over the three draws.

Only the last position is changed, in all 6 layers and 24 heads at once:

| Arm | Attention weights of the last position | Values at earlier positions |
|---|---|---|
| Identity | own | own |
| **Where** | donor | own |
| **What** | own | donor |
| **Both** | donor | donor |

The last position's own value, its MLPs and its residual stream always stay live and belong to the recipient. Anything that
`Both` does not repair is therefore attributed to the current word's own path, not to attention over earlier tokens.

**Control:** the same arms with a donor that also **failed** (same last position and copied word, different current word).
This measures how often any swap changes the answer. Contexts lacking either donor type are excluded and counted; at least
1,938 lack a failed donor.

**Reverse direction:** the same number of correctly copied recipients per last position and copied word (or all, if fewer),
with failed donors, measuring how often copying **breaks**.

## Measures

- **Repair rate** of an arm: share of missed recipients whose answer becomes the copied word.
- **Net repair**: repair rate minus the same arm's rate with failed donors. `W`, `T` and `B` are the net repairs of Where,
  What and Both.
- Every rate is computed two ways: each context equal, and each (step, copied word) pair equal.

## Checks before any reading

- Identity must reproduce every greedy answer whose stored margin is at least 0.01, with logits within 0.01. Otherwise stop.
- On 100 contexts, `Both` with the recipient as its own donor must equal identity to the same tolerance.
- At least 80% of missed contexts must have both donor types. Otherwise: inconclusive.

## Verdict: first matching row

| Label | Condition |
|---|---|
| Not attention | `B` < 0.5: the current word's own path, or something these swaps miss |
| Wrong place | `W` >= 0.5 and `W` >= 2 `T` |
| Weak signal | `T` >= 0.5 and `T` >= 2 `W` |
| Needs both | `W` < `B`/2 and `T` < `B`/2 |
| Mixed | anything else |

The label stands only if all three hold; otherwise the result is **mixed**, with the disagreement reported:

1. both weightings give the same label;
2. at least two of the three steps give that label on their own;
3. for Wrong place or Weak signal, the same arm also has the higher break rate in the reverse direction.

## Reported, not judged

Results by step, block and copied word; repairs among misses with a margin above the median (0.23); each layer swapped alone;
and the share of attention on the correct earlier copies, for misses and successes.

## Limits

- `empirical`, one model and one template. "What" covers everything the values carry, including signal for rival words, so
  Weak signal means the content sent was not good enough, not strictly that it was small.
- Donors differ in more than the current word. A repair shows that the swapped part is sufficient, not which upstream
  computation set it.
- The result chooses what to explain next. It adds no certified coverage and tests no rule.
