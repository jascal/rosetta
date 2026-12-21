# Preregistration: do failed copies follow from adding two word effects on the scores?

Registered 2026-12-21, before any host logits were analysed for this question. `open` until run.

**Idea.** The [swap test](copy-attention-outcome.md) suggests a failure belongs to a combination of the current word `w` and
the word to copy `c`. The simplest account is additive: each word shifts the host's logits by a fixed amount, and copying
fails when the shifts together put a rival token above `c`. If so, two tables of word effects predict which **unseen pairs**
fail, and show which effect does the damage.

**Already seen.** On the existing 80 words: all answers, the word effects on miss rate, the swap results, and the baseline
figures below. No logits beyond the top-two margins have been looked at.

## Data and model

- [Exhaustive copy domain](exhaustive-copy-outcome.md), pythia-14m, float32. Steps: name to colour, colour to animal, animal
  to place, at the 13 last positions in blocks 3 to 7. Each position is analysed separately.
- For each of the 400 pairs `(w, c)`, take the host's mean logits over the 400 contexts sharing that pair.
- **Additive model**, for each token `t`: `mu(t) + alpha_w(t) + beta_c(t)`, fitted by least squares to the training pairs,
  with each set of effects summing to zero. No answer or miss rate is used in the fit.
- **Tokens:** the 20 possible copy words plus every token in the host's top five in any training context.
- **Predicted margin** of a pair: predicted logit of `c` minus the highest predicted logit of any other token.
- **Held-out pairs:** five folds, `fold = ((i + j) mod 20) // 4`, with words in ascending token id. Every word keeps 16 of its
  20 pairs in training. All scores below come from pairs held out of the fit.

## Measure

A pair is **risky** at a position if the host misses at least one of its 400 contexts. The measure is the AUC of the predicted
margin for telling risky from safe held-out pairs, averaged over positions within a step, then over the three steps.
**Error** means 1 - AUC.

**Baseline**, already computed: the sum of the two words' log-odds of missing, from training pairs only. Its AUC is 0.932,
0.954 and 0.924 by step, **0.937** overall, so its error is 0.063.

## Is the bar reachable?

The same margin computed from a pair's **actual** mean logits, with no additivity assumed, is the ceiling. If its error is
more than a third of the baseline's (above 0.021), the measure cannot support a verdict: **inconclusive**, and stop.

## Verdict on the existing words

| Result | Condition |
|---|---|
| Additive | error at most half the baseline's, overall and in at least 2 of 3 steps |
| Not additive | error no lower than the baseline's overall |
| Partial | anything else |

**Which effect does the damage?** Judged only if Additive. For each held-out pair take its strongest rival under the model and
split the predicted margin into five terms: the fixed gap between `c` and the rival; the effect of `w` on the rival; of `w` on
`c`; of `c` on the rival; and of `c` on itself. Each term's **share** is its mean over safe pairs minus its mean over risky
pairs, divided by the same difference for the whole margin. **"Rival push from the current word"** is supported if its share is
the largest overall and at least 0.5 in at least 2 of 3 steps. Otherwise the largest term is reported with no named account.

## Fresh words

Only if the existing words give Additive: commit the results, then run the host once on the 80 fresh words listed in the
[weights test](copy-word-weights-prereg.md), and apply exactly the same procedure, baseline and thresholds. The baseline is
recomputed there. A position counts if it has at least 10 risky and 10 safe pairs, and a step counts if at least 2 of its
positions do. Fewer than 2 counted steps is inconclusive, and "2 of 3 steps" then means at least 2 counted steps. The idea is
**confirmed** only if the fresh words also give Additive.

## Reported, not judged

- AUC for pairs missed in at least 10% of contexts. The baseline there is 0.952, 0.973 and 0.756.
- Whether the model's strongest rival is the pair's commonest wrong answer.
- A guard that copies only above a margin threshold, set on training pairs to give no misses: its held-out coverage and misses.

## Limits

- The effects are statistical. "Effect of the current word" includes its influence through attention, so this does not
  separate the pathways the swap test tried to separate.
- The additive tables are fitted to the host's logits. They would be a shorter description than a pair list, not an
  explanation of where the effects come from.
- Any resulting rule still has to pass `dl/equiv.dl` before it counts as certified.
