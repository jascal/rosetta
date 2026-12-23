# Why do rules for the language model stall near 73%? Plan

Written on 2026-12-23, before any of these checks was run. See the [outcome](why-rules-stall-outcome.md). **Diagnosis, not a test:** the 60 tasks of the [last study](language-model-states-outcome.md) are used
again, so nothing here can confirm a method. The search is the version guided by answers.
After a trial of the first six planted chains (all found exactly) the sample sizes were cut to save time; nothing else had been run.

Three suspects: the **search** misses better rules, the **language** cannot express them, or the model follows **no short rule**.

| Check | What is done | How it is read |
|---|---|---|
| Planted rules | 24 random chains of three or four steps from the language; on 27% of sequences the answers come from another random chain. Does the search get as close as the planted chain itself? | Within 1 point on most: the search copes with this much disagreement at this length. Clearly short: the search is a suspect |
| Four times the budget | every fifth task (00, 05, ..., 55), 12,000 partial results carried instead of 3,000 | Gain under 1 point: more of the same search is not the answer |
| Learned predictor | the same 12 tasks, 8,000 new sequences each. A small neural network learns the model's answers from 1,600, 4,000 and 9,600 sequences and is scored on the 800 the rules were judged on | Far above the rule: there is regularity the rule misses, so search or language is to blame. Near the rule: no evidence of more regularity, though a larger network or more data might find some |
| Reordered examples | all 60 tasks, 200 unseen sequences, the same 12 worked examples in two other orders. How often does the model agree with itself? | Low: much of what the rule misses depends on accidents of the prompt, not on the task. High: the behaviour is stable and the rule is what falls short |

The language is the suspect if the learned predictor is far above the rule while the planted and budget checks clear the search.
