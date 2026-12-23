# Can small facts about single tokens be added up into the model's decision?

**No, not in this form.** Pilot on pythia-160m, 12,000 contexts of real text, 2026-12-23. Exploratory, no criteria fixed in advance, all numbers `empirical`.

**What PIC predicts, and what is open.** The [PIC specification](https://github.com/jascal/pic) says a decision is a sum of contributions from the model's internal parts,
then the largest total wins (sections 1.3 and 6.5). It takes as given how each part computes its contribution from the input. Open: can that be broken into small
facts about the input that also add up?

**Already known.** No small set of heads reproduces a behaviour once the rest is removed (`lm-sae`, `docs/circuits/reconstruction.md`). Additive rules *learned from text*
reach about 35% agreement on real text (`pil`, `docs/notes/wikitext_gated_rescue.md`). [N-gram rules](natural-text-outcome.md) cover 5.0% of validation text at 5% error. We found
no earlier test that asks the model itself what each earlier token contributes.

**Method** (`experiments/additive_contributions/pilot.py`). Every contribution is the model's own answer with all other tokens masked out, so no fact suffers from lack
of data. The target is its greedy answer with the whole context (up to 128 tokens).

| How the last eight tokens are used | Agreement | When the model is sure | Coverage, threshold set at 5% error |
|---|---|---|---|
| all eight read together | **43.8%** | 75.9% | 5.4% |
| three at a time (last + two earlier), added with fitted weights | 32.3% | 64.8% | 2.0% |
| two at a time (last + one earlier), added with fitted weights | 24.2% | 50.7% | 0.4% |
| the same two, simply added | 8.8% | 22.6% | 0.0% |
| *only the last three, read together* | 28.9% | 61.0% | 1.9% |
| *only the last two, read together* | 23.6% | 50.2% | 0.2% |

"Sure" means a probability of at least 0.8 with the whole context (9% of contexts). Weights and thresholds were fitted on half of the articles and scored on the other half.

## Reading

- **Adding barely helps.** Facts about two tokens, added over eight places, match what the last two tokens give alone. Facts about three gain 3 points over the last three.
  Most of the gap to reading all eight together stays open.
- **The additivity in PIC is at the last step, over internal parts.** It does not carry back to the input tokens, because the layers have already combined them.
  That fits PIC, which treats the layers as a separate, recursive stage (section 6.5).
- **There is little room for any rule over the last eight tokens.** Even the model itself, shown only those eight, covers 5.4% at about 5% error, close to the n-gram rules'
  5.0%. This depends on using its margin as the confidence; another confidence could do better.

## Limits

- One small model, one corpus, windows of eight tokens, and one way of removing tokens (masking, positions kept).
- One weight per contribution. Weights that depend on the tokens would be a larger program, and were not tried.
- Only even-numbered validation articles were used. The odd ones are untouched.

## What follows

No full study: the pilot is far below the 5.0% it had to beat. Results: `reference/benchmarks/additive_contributions/pilot.json`.
