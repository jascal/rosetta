# Does looking inside a language model find a closer rule than its answers do? Criteria

Written on 2026-12-23, before any test task was collected. The study has since run: see the [outcome](language-model-states-outcome.md).

**Question.** In the [previous study](internal-states-outcome.md), on small models of our own, a search guided by internal states did about as well as one guided by
answers alone (17 and 14 of 30). Is that different for a real language model?

**Setting.** Qwen2.5-1.5B (base) sees 12 worked examples of a random one- or two-step list program (8 digits in, 8 digits out) and then new digits. It is usually
confident, but often follows a rule of its own. **The target is what it answers, not what the task intended.** No short rule is expected to match it exactly,
so the measure is agreement on inputs the search has not seen.

**Method, frozen with this file:** `py/search_imperfect_rules.py`. Every rule of two steps, with a value table, is tried in all versions. The guide ranks the two- and
three-step results; the best 3,000 of each are carried one step further. The closest rule on 1,600 sequences is judged by `dl/equiv.dl` on 800 others (6,400
answers). Same code and budget for all versions:

| Version | What ranks the partial results |
|---|---|
| own | the model's states during this task: layers 12, 16 and 20 of 28, where each answer is about to be written |
| **answers** | the model's answers on the same sequences, scored in the same way. **The one to beat** |
| other | the same states during the next task: same model, same inputs, wrong task |
| unguided | random order |
| both (reported only) | own and answers together |

**Test tasks:** 60 new ones (`experiments/in_context_tasks/collect_tasks.py`, group 1). None shares its behaviour with a development program. A task counts if the
model is confident (probability over 0.5) on 80% of 160 trial sequences and no digit makes up over 70% of its answers. This is decided before any search.

**Verdict.** A task is won if the two agreements differ by more than 0.2 points; otherwise it is a tie. A comparison holds if own wins more tasks than it loses with
p < 0.05 (two-sided sign test, ties left out).

- **"States help beyond the answers":** own against answers holds, own against other holds, and the average lead over answers is at least 1 point.
- **"A small lead":** the same, but the average lead is under 1 point.
- **"Not shown":** anything else.

One round. The outcome is published whichever it is, with the average agreement of every version.

**Development** (18 tasks): two-step rules alone 77.8%, unguided 78.5%, other 78.7%, answers 79.6%, own 79.9%. Those figures for own and other used all layers. The layers
above were then picked from five alternatives: 79.9%, better than answers on 5 tasks and worse on 1. Being picked, that is likely to flatter it.
*Other* has not been run with the picked layers.

**Predicted:** "not shown" (about 65%) or "a small lead" (about 30%); average lead over answers between -0.3 and 0.7 points; own against other holds.
