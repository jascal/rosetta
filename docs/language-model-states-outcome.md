# Outcome: does looking inside a language model find a closer rule than its answers do?

**Verdict: "not shown", and in this setup the answers were the better guide.** On 60 new tasks for Qwen2.5-1.5B, the search guided by the model's internal states
found a closer rule than the search guided by its answers on 2 tasks, and a less close one on 15 (43 ties). On average it agreed with the model on 73.2% of unseen
answers, against 73.6%. All numbers are `empirical`.

[Criteria](language-model-states-criteria.md), frozen in 7513868 before any test task was collected; one round, every search judged once by `dl/equiv.dl`.

## Results

| What guided the search | Average agreement with the model, 60 tasks |
|---|---|
| **answers** (the one to beat) | **73.57%** |
| own states and answers together | 73.26% |
| own states | 73.17% |
| states from another task | 72.03% |
| unguided | 71.80% |

| Comparison | Average lead, points | Better / worse / tie | p | Holds |
|---|---|---|---|---|
| **own against answers** | **-0.39** | **2 / 15 / 43** | 0.002, in favour of answers | **no** |
| own against another task's states | +1.14 | 29 / 7 / 24 | 0.0003 | yes |
| own against unguided | +1.37 | 38 / 8 / 14 | 0.00001 | yes |
| both against answers | -0.30 | 3 / 14 / 43 | 0.013, in favour of answers | no |

"Better" and "worse" mean a difference of more than 0.2 points. The test needed own to beat both answers and another task's states.

**Prediction check.** "Not shown" was predicted (65%), and so was the lead over another task's states. The average lead over answers was predicted between -0.3 and
0.7 points and came out just below that. That answers would be reliably better was not predicted.

## What this shows

- **The states do carry information about the task.** The right task's states beat the wrong task's, for the same model on the same inputs.
- **They added nothing to the answers here.** Adding states to the answers made the result slightly worse, not better.
- **The lead seen in development did not repeat.** There, the same version led answers by 0.37 points (5 better, 1 worse) on 18 tasks, after being picked from five.
  The criteria warned that this was likely flattering.
- **Guidance made little difference overall.** The best guide gained 1.8 points over none, and taking the best of all five versions on each task, with hindsight,
  gives 73.8%. A better guide of these kinds would not have closed the gap to the model. Whether the rule language, the search budget or the lack of
  any short rule is to blame was not tested.

## Limits

- One model, one task format, and one simple way of using states: how much of a fixed set of directions from three layers a candidate explains. Another
  way of reading the states could do better.
- The finding that answers are *better* was not one of the registered verdicts. It is the same registered test read in the other direction.
- One task (17) accounts for 7 points on its own. Without it the average lead would be -0.28; the count of tasks barely changes.
- These rules are mostly not faithful programs. Every version reached 95% agreement on only 5 of 60 tasks.
- Of 174 programs drawn, 60 passed the confidence and variety checks. On those the model gives the intended answer only 55% of the time, which is why its
  own answers are the target.

## What follows

The round is over. Together with the [previous study](internal-states-outcome.md) (17 against 14 of 30, too close to tell), this is two settings in which internal
states gave no demonstrated advantage over answers as a search guide. The line stops here unless there is a different way of using states, or a setting where
answers say little, with its own criteria.

Files: `py/search_imperfect_rules.py`, `experiments/in_context_tasks/`, `reference/benchmarks/language_model_states/` (tasks, inputs, answers, every search result).
