# Criteria: does a half-step rule predict pythia-1.4b's confident mistakes?

Written 2026-12-21, before any wrong answer in the new formats was read. **Not run.**

**Question.** In the [number-sequence test](number-sequence-outcome.md) the rule was also the correct answer, so agreement
could just mean the task was easy. A rule that predicts the host's *mistakes* cannot be explained that way.

**Hypothesis, from those answers.** When the host is confident and wrong at an even step, it adds **half the step**:
` 311, 307, 303, 299, 295,` gives 293. This fits 54 of the 55 confident mistakes at even steps.

**How thin that evidence is.** 21 of the 55 are at steps 2 and -2, where half the step is just 1, and 27 are at
steps 4 and -4, where it is just 2. Only 7 mistakes have steps of 6 or more; the rule fits 6. Only those steps can separate
"half the step" from "always 1" or "always 2", so only they decide this test.

## Task

- **Host.** EleutherAI/pythia-1.4b, float32, greedy next token.
- **Contexts.** Arithmetic sequences of 4, 6 or 8 terms; steps 2, 4, 6, 8, 10, 12, 16, 20 and their negatives; every start for
  which all terms and the next stay in the format's single-token range. All contexts are used.
- **New formats:** ` 3 and 5 and 7 and` (0 to 557), one number per line (0 to 530), ` 3 -> 5 -> 7 ->` (0 to 557). None appeared in the
  earlier test, which used commas.
- **Mistake:** top probability at least 0.5, and the answer is a number other than the correct one. Answers that are not
  numbers are counted separately.
- **Deciding domain: mistakes at steps of size 6 or more.**
- **Rule, fixed now.** `next = last + (last - previous) / 2`. Nothing is fitted.

## Verdict

An unmodified `dl/equiv.dl` counts how many mistakes the rule predicts exactly.

**Comparison rules,** scored on the same mistakes: add 1, 2 or 10 in the right direction; repeat the last term; go back one
term; the correct answer off by one either way; twice the step.

| Verdict | Condition on the deciding domain |
|---|---|
| **Pass** | the rule predicts at least 50%, **and** at least twice as many as the best comparison rule, **and** at least 30% in each of the three formats |
| **Fail** | it predicts under 25%, or no more than the best comparison rule |
| **Mixed** | anything else |
| **Not testable** | fewer than 300 mistakes, or fewer than 50 in any format |

**Always reported:** results by format, step and length; the full tally of wrong step sizes; steps 2 and 4 separately; and how
often the host is confident and *correct* at each step.

**Consequence.**
- Pass: a rule has described the host rather than the task. The next question is *when* it makes the mistake.
- Fail or mixed: stop this line, add no replacement rule, and write up what the project has established overall.

## What was looked at beforehand

A random 2,400 contexts per format, about a tenth, printing only **how many** confident mistakes there were
(`experiments/half_step/feasibility.py`). No wrong answer was printed or stored.

| Format | Confident | Mistakes, all steps | Mistakes, steps of 6 or more | Expected in the full set |
|---|---:|---:|---:|---:|
| and | 363 | 31 | 13 | about 130 |
| one per line | 398 | 35 | 22 | about 210 |
| arrow | 424 | 139 | 75 | about 750 |
| semicolon (dropped) | 196 | 17 | 4 | about 40 |
| space (dropped) | 13 | 4 | 0 | none |

The two dropped formats would give too few mistakes to judge. Arrow will supply about two thirds of the mistakes, which is why
each format has its own condition.

## What a pass would not show

When the mistake happens, since the domain is chosen using the host's own answers; how the host computes it; or that other
hosts do the same. The rule says nothing about the far more common contexts where the host is confident and right, or not
confident.
