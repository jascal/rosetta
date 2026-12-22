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

## Round 2: a richer language. Fail, 11 of 23 (48%)

[Criteria](unlisted-operations-round2-prereg.md), method frozen in `b4bdd5b`. Seven models were left out because the old method recovers
them. Of the other 23, 11 were recovered (needed: 70%), and none of 30 controls. The prediction was 40% to 70%.

Success went by kind of operation. The language could say four of the batch's eight kinds, and every remaining model built on one of those
was recovered. The other four failed every time:

| Never recovered | What it needs |
|---|---|
| smallest digit that does not occur | choosing among digits, not places |
| first value that occurs exactly once | selecting by a computed count |
| card shuffle of the two halves | an arbitrary fixed rearrangement |
| length of the block of equal values | two measurements combined |

So the search is reliable once the words exist, and the vocabulary is the bottleneck.

*Procedure:* a first attempt was stopped during training because another program had used up the machine's memory. Nothing had been saved or
judged. The run was restarted with the same seed.
