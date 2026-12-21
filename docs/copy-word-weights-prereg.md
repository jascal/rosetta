# Preregistration: do the weights alone predict which words break copying?

Registered 2026-12-21, before any weight-based score was computed. `open` until run.

**Question.** The [word-pair guard](exhaustive-copy-outcome.md) lists where pythia-14m copies without error, read off its
answers. Can a score computed from the weights, with no forward pass on a domain sequence, predict which words are risky?

**Already seen.** On the development domain (the existing 80 words): all host answers, the common wrong answers
(` black`, ` coron`, ` brown`), and miss-rate quantiles per word. So that domain can only choose a score. The verdict
comes from fresh words.

## What is predicted

Three copy steps have misses: name to colour, colour to animal, animal to place. For each step, over blocks 3 to 7:

- **current-word miss rate**: share of contexts where the host does not copy, for each of the 20 current words;
- **copied-word miss rate**: the same, for each of the 20 words that should be copied.

That gives six groups of 20 words: three steps by two roles. The two separator steps are already near-exact and are left out.

## Candidate scores (complete list)

`U` is the unembedding, `E` the embedding, `LN` the final layer norm. Higher means riskier.
`direct0(w,t) = U[t] . LN(E[w])`. `direct1` replaces `E[w]` by `E[w] + MLP0(LN0(E[w]))`, with LN0 the layer-0 pre-MLP norm.
`margin_v(w,c) = direct_v(w,c) - max over t != c of direct_v(w,t)`, with t over the whole vocabulary.

| Role | Candidates |
|---|---|
| current word w | `-mean over c of margin_0(w,c)`; the same with `margin_1` |
| copied word c | `-mean over w of margin_0(w,c)`; the same with `margin_1`; `max over t != c of (u_c . u_t) / (u_c . u_c)`, where u is U minus its mean row |

**Baseline:** the token id, a rough proxy for word frequency, with its sign chosen on development data.

## Procedure

1. Compute the scores on the development words. For each role keep the candidate with the highest mean Spearman correlation
   with miss rate over the three steps. If the best is below 0.3, that role **fails** and is not tested further.
2. Commit the code, the chosen scores, the baseline's sign and the fresh words' scores.
3. Only then run the host on the fresh domain: same template and length, all 160,000 sequences, float32 greedy.

**Fresh words** (single tokens, none in the development lists; only tokenization was checked):

- name: George Henry Robert William Richard Charles Joseph Daniel Michael Andrew Simon Martin Alan Frank Jack Harry Adam Eric Kevin Brian
- colour: navy coral bronze copper cream lime olive rose ruby sand charcoal plum mint deep warm cool soft rich thick thin
- animal: elephant monkey snake turtle eagle whale shark spider bee ant rat bull camel crow dragon worm butterfly chicken lamb pony
- place: hotel airport museum restaurant theater prison factory island mountain valley bridge temple castle palace court bank store shop kitchen garage

Too few unused colours are single tokens, so the last seven are other adjectives. The development list also mixes in some.

## Verdict, on the fresh domain only

**Validity first.** Plain copying over the three steps must miss between 0.1% and 20% of contexts. A group counts only if at
least 10 of its 20 words have a nonzero miss rate, and each role needs at least 2 counted groups. Otherwise: inconclusive.

**Per role**, using the mean Spearman correlation over counted groups:

| Result | Condition |
|---|---|
| Pass | at least 0.6, permutation p < 0.01 (10,000 shuffles within groups), and at least 0.1 above the baseline |
| Fail | below 0.3, or not above the baseline |
| Partial | anything else |

**As a guard.** In each step allow the 10 lowest-scoring current words and the 10 lowest-scoring copied words, and copy only
when both are allowed. Pass if its miss rate is at most a quarter of plain copying's on the same steps. The baseline guard is
reported beside it.

**Overall:** the weights explain the one-word structure only if both roles pass and the guard passes. If both roles fail, this
route is closed for these scores. Anything else is reported as partial, with no new scores tried on the fresh words.

## Limits

- A pass is a prediction from weights, `empirical` on one model and template. It is not a causal account and not a
  certificate: any resulting guard still has to go through `dl/equiv.dl`.
- A fail rules out these five scores, not every weight-based explanation.
- Reported but not judged: whether the token that achieves each maximum is the host's commonest wrong answer.
