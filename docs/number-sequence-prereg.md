# Criteria: does one rule describe a confident host on number sequences?

Written 2026-12-21, before any host answer on this task was read. **Not run.**

**Question.** On copying, one rule matched a confident host almost everywhere. Does that hold on a task where the answer is
computed and does not appear in the context?

## Task

- **Contexts.** Arithmetic sequences written ` 3, 5, 7, 9,`. Lengths 4, 5 and 6 terms; steps -10 to 10 except 0; every start
  for which all terms and the next one lie in 0 to 557, the range where every number is one token for this tokenizer.
  Each context ends in a comma. All 31,830 are used (30,171 without step 1).
- **Host.** EleutherAI/pythia-1.4b, float32, greedy next token.
- **Confident** means top probability at least **0.5**. No other cutoff can decide the result.
- **Rule, fixed now.** `next = 2 * last - previous`. It needs a table giving each number token its value (558 entries). No
  part of it is fitted to the host.
- **Deciding domain: confident contexts with step other than 1.** Counting up by one is familiar enough to be recalled, so
  step 1 is reported separately and cannot help the result.

## Verdict

An unmodified `dl/equiv.dl` counts mismatches. An answer that is not a number counts as a mismatch.

| Verdict | Condition on the deciding domain |
|---|---|
| **Pass** | mismatches at most 1%, **and** at most 5% at every step with at least 100 confident contexts |
| **Fail** | mismatches above 5% |
| **Mixed** | anything else; name the steps that break it |
| **Not testable** | fewer than 1,000 confident contexts, or fewer than 3 steps with at least 100 |

A clean verdict with zero mismatches would also be `proved` on that domain. Any other result is `empirical` apart from the
exact counts.

**Always reported:** the share of contexts left out as not confident, results by step and by length, mismatches over all
contexts, and results at cutoffs 0.7 and 0.9 as description only.

**Comparisons:** `last + 1`, repeating the last term, and a lookup on the last two terms learned from a random half of
the contexts and scored on the other half.

**Consequence.**
- Pass: the approach has worked on two unlike tasks; choose a third, less regular one.
- Fail: treat the copying result as specific to copying, and do not present this as a general method.
- Mixed: no new rules are added to rescue it; any follow-up needs its own criteria.

## What was looked at beforehand

Only how often hosts are confident, never what they answer (`experiments/confidence_split/number_sequence_feasibility.py`).
Share of contexts with top probability at least 0.5, for 6 terms:

| Host | step 1 | 2 | 3 | 5 | 10 | -1 |
|---|---:|---:|---:|---:|---:|---:|
| pythia-160m | 0.60 | 0.03 | 0.01 | 0.02 | 0.01 | 0.02 |
| pythia-410m | 0.99 | 0.67 | 0.01 | 0.06 | 0.09 | 0.88 |
| **pythia-1.4b** | 1.00 | 0.87 | 0.06 | 0.18 | 0.19 | 0.96 |
| pythia-2.8b (float16) | 1.00 | 0.99 | 0.46 | 0.43 | 0.79 | 1.00 |

- pythia-160m is confident only on step 1, so it cannot be tested. pythia-1.4b was chosen as the smallest of these hosts
  likely to reach three testable steps while running in float32.
- That scan allowed starts up to 999 where tokens permitted, so its counts differ slightly from the task's.
- **Known weakness:** steps 2 and -1 will supply most confident contexts. That is why the per-step condition exists.

## What a pass would not show

That the host computes the rule internally, that it holds on irregular sequences or other formats, or that a standalone
program could tell when to abstain.
