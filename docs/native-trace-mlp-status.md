# Run D status: stage 1 complete, stage 2 planned and not run

Recorded 2026-12-21. The [preregistration](native-trace-mlp-prereg.md) is unchanged. All results are **empirical**, on
one pinned checkpoint and run C's 114 contexts (96 copy, 18 control). There is no circuit and no equivalence
certificate. The `certified` bit on a plan query means only that the plan is well formed.

## Stage 1: whole-MLP ablation at the answer position

All 4,218 interventions are retained. The identity arms changed no answers, and the cumulative `k=1` arm agrees with
the layer-0 sweep. The registered rule for H-B (some layer's answer-position MLP is necessary) is met.

| Layer zeroed | Copy rows flipped /96 | All rows flipped /114 |
|---:|---:|---:|
| 0 | 83 | 100 |
| 23 | 10 | 19 |
| 22 | 8 | 15 |
| 1, 19 | 2 each | 4, 5 |
| 14, 15, 16, 21 | 1 each | 7, 6, 4, 5 |
| the other 15 | 0 | 0 to 6 |

**Correction.** The message of commit `2b2ecec` gives 19/96 and 15/96 copy rows for layers 23 and 22, and "at most 7 of
96" for every other layer. Those numerators are all-row counts out of 114. The copy-row counts are 10, 8 and at most 2.
Its layer-0 count is right, and the retained [summary](../reference/benchmarks/qwen25_mlp_ablation/summary.json) was
always right.

Necessity under deletion does not locate the copy mechanism. The later
[layer-0 exchange study](copy-mechanism-discovery-outcome.md) preserved 96/96 copy answers when layer 0's output was
replaced by that of a donor with the same final token.

## Stage 2: whole-sequence ablation, not run

The plan (`plan2.json`) has 1,140 requests: 114 contexts by 10 layers (0, 1, 7, 14, 15, 16, 19, 21, 22, 23). No stage-2
request has been made and the plan is not frozen. Two earlier plan checks failed and are retained with the passing one.
On 2026-12-21 the passing check replayed, and the current module regenerated `plan2.json` identically in a scratch copy.

**Deviation: 10 arms, not at most 6.** The preregistration's arm table allows at most 6 full-sequence arms, but its
layer-set rule selects 10 layers. The two conflict because nine layers flipped a copy answer. The plan follows the rule
and drops no layer, since choosing six now would be a choice made after seeing stage 1. The cost estimate made for the
smaller stage no longer applies.

**What stage 2 can still show.** H-C and H-A both require that no single-layer arm flips a copy answer. Stage 1 already
rules both out, so stage 2 can only describe how earlier positions matter.

**Before running it:**

1. Fix the driver's freeze. `py/run_mlp_ablation2.py` hashes `interventions.jsonl` and then appends stage-2 results to
   that same file. `evaluate`, or a resumed `intervene`, then stops with `frozen file changed: interventions.jsonl`
   (reproduced in a scratch copy). A separate stage-2 journal would also leave stage 1's evidence untouched.
2. Restore the pinned binary and bundle, which are no longer in `/tmp`. The exchange study rebuilt both the executable
   and the weight file with matching SHA-256 hashes.
3. Freeze and commit the plan before the first request.
