# Outcome: operations nobody listed

Rounds under the [protocol](unlisted-operations-protocol.md), newest last. Results, programs and the opened batches:
`reference/benchmarks/unlisted_operations/`.

## Round 1: one general step. Fail, 0 of 29

[Criteria](unlisted-operations-round1-prereg.md), method frozen in `4dace84`. One model was left out because the old method recovers it.
None of the other 29 was recovered, nor any of 30 controls. The prediction was 30% to 60%.

The author's own "unfamiliar" examples had suggested 22 of 26. **Choosing your own test operations made the method look far
better than it is.** All 30 models had learned their programs (at least 99.9% of cases), so the method is at fault, not the models.

Batch 1 asked for things the recipe cannot say:

| Missing ability | Example from the batch |
|---|---|
| use a value as a position | the value at the place named by the own value |
| compare one quantity with another | how often does the value equal to this *place* occur? |
| keep a value only under a condition | the own value if no later one is larger, else 0 |
| read something next to the match | what stood right after the previous occurrence? |
| build up step by step | the longest rising subsequence ending here |

*Procedure:* the run hit a time limit after 16 models and all controls. The other 14 models were judged afterwards with the same frozen
code. No model was judged twice, and the batch was opened only after the last one.
