# Unlisted operations, round 1 criteria: one general step

Written 2026-12-21, before any sealed operation was seen. Finish line and exclusions:
[the protocol](unlisted-operations-protocol.md). **Result:** [fail, 0 of 29](unlisted-operations-outcome.md).

**Idea.** Replace the list by a recipe. A general step selects positions by a condition on place and value, then orders them and picks
one, or summarises them (`py/general_steps.py`: 24 windows x 37 relations x 39 outputs = 34,632 steps).

**Method, frozen with this file:** `py/recover_unlisted.py`. It runs the old search first. If that fails, it tries the general step alone,
after one old step or before one, each with an optional value table. It uses behaviour only, not the model's internal states.

**Run once:** 30 models and 30 random-weight controls from sealed batch 1.

**Development:** last round's 30 models with an unfamiliar operation. Four are left out because the old method recovers them. Of the other
26, 22 are recovered; the 4 missed are the ones whose models follow their own program on under 99.9% of cases. This flatters the
method: its author knew those three operations. Controls: 0 of 10.

**Prediction:** between 30% and 60%. A blind author will have thought of things this recipe does not cover, such as runs of equal values,
or values used as positions.
