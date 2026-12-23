# What rosetta has established

Written 2026-12-21, updated 2026-12-23. This is a summary; each linked document holds the evidence and limits. `proved` means a clean Datalog
certificate over a stated finite domain. `empirical` is a measurement. `open` is neither.

## In short

- **The checking works.** Small finite domains can be checked completely, and the checker has repeatedly rejected rules that
  looked right on samples.
- **Rules have matched models closely only on narrow tasks,** mainly copying from the context.
- **Small planted algorithms can often be recovered** by a fixed method: [six of six](planted-algorithms-outcome.md) fresh toy
  transformers with 3 to 5 symbols, and [four of nine](relational-rules-outcome.md) hard ones with more. Both registered verdicts are
  "mixed". Most of the misses were hosts that do not follow their own program on unusual inputs.
- **Small transformers trained on generated programs are recovered** at [one, two and three combined operations](generated-programs-outcome.md)
  (30, 30 and 28 of 30; no controls). Recovery collapses at four operations (7 of 30), and with one operation the search language lacks
  (4 of 30). A later search that builds steps from parts recovers [25 of 27](unlisted-operations-outcome.md) with a sealed operation; 16 of
  those 25 involve operations that had also turned up in practice sets.
- **Functions that people wrote for another purpose are mostly recovered too:** [success in the third round](people-written-functions-outcome.md), after
  17 of 32 and 24 of 35. The frozen method recovered 31 of 32 on an easy batch and 25 of 32 on a repeat, and none of 30 random-weight controls. Misses are mostly
  functions with three dependent steps or two joined results.
- **No language model has been reduced to a small faithful program.** On ordinary text, the best rule set covers about 5%.
- **Looking inside the models has not yet been shown to beat looking at tokens and answers.** At five combined operations, a search
  [guided by a model's internal states](internal-states-outcome.md) recovers 17 of 30, against 3 with another model's states and 2 unguided. Guided by
  the model's answers alone it recovers 14, too close to tell apart. On a [real language model](language-model-states-outcome.md) (Qwen2.5-1.5B, 60 tasks), answers
  were the better guide: states gave a closer rule on 2 tasks and a less close one on 15.
- **Short rules stall near 73% on that language model, and [the search is not the reason](why-rules-stall-outcome.md).** A small network predicts the model's answers far
  better (89% against 78% on 12 tasks), and the model agrees with itself on only 66% of answers once the worked examples are reordered.
- **Small facts about single tokens do not add up to a decision.** On real text, a [pilot](additive-contributions-pilot.md) added the contributions of the last eight tokens, asked
  from the model two or three tokens at a time: 24% and 32% agreement, against 44% when the model reads the eight together.

## What is `proved`

Each holds only on its domain, against recorded answers from one model.

| Result | Domain |
|---|---|
| [Composed rule equals the threx toy model](../reference/threx/COMPOSED_CERTIFICATE.md) | all 25 input pairs of one template |
| [Copying at the separator](exhaustive-copy-outcome.md), pythia-14m | 640,000 contexts of one finite template |
| [Copying with a word-pair guard](exhaustive-copy-outcome.md), pythia-14m | 3,952,058 of 4,320,000 contexts (91.5%), using 3,614 rules |
| [Copying with one rule](confident-copy-outcome.md), pythia-14m | 1,777,244 contexts where the model is at least 70% confident; cutoff chosen after seeing the data |
| [Guarded copying](guarded-copy-benchmark.md), Qwen2.5-0.5B | 96 fresh cases; the same guard [fails on broader sets](copy-generalization.md) |
| [31 learned circuits](native-trace-runb-outcome.md), Qwen2.5-0.5B | 86 to 102 cases each |
| [Tables for three planted algorithms](planted-algorithms-outcome.md), toy transformers | every input: 177,147 contexts each for two, 2,500 for one |
| [Counting up by one](number-sequence-outcome.md), pythia-1.4b | 1,657 confident contexts |

These are the main certificates, not every one retained in the repository.

**Not proved, despite the file name:** the `CERTIFICATE.md` files under `models/` are historical `empirical` measurements.
pythia-160m's rules disagree with the model on 71.9% of the ordinary-text contexts they answer.

## What was tried and did not work

| Question | Result | Source |
|---|---|---|
| Can short token rules cover real text? | 4.84% coverage at 4.63% disagreement, from 16,280 rules. Coverage was still growing, but slowly for its cost | [Natural text](natural-text-outcome.md) |
| Do neuron traces help find rules? | No added certified coverage; zeroing the selected neurons never changed a copy answer | [Run B](native-trace-runb-outcome.md), [run C](native-trace-runc-outcome.md) |
| Do compiled tensor-product rules help? | No added certified coverage. On one of the two tasks they were never consulted | [Outcome](compiled-tpr-outcome.md) |
| Can sparse features or the Jacobian lens drive rules? | Failed their checks, so not built | [Features](../SAE_BRIDGE.md), [lens](../JLENS_BRIDGE.md) |
| Can the weights predict which words break copying? | Not with the five scores tried | [Word weights](copy-word-weights-outcome.md) |
| Is attention the cause of those failures? | Registered answer "not attention", but the control was badly designed | [Attention](copy-attention-outcome.md) |
| Do word effects simply add up? | Inconclusive | [Additive](copy-additive-outcome.md) |
| Does copying in Qwen3.5-4B reduce to token rules? | Swapping internal parts moves some answers, but no token rule was certified | [Index](experiment-index.md) |
| Does one rule fit a confident model on number sequences? | Mixed: 1.39% mismatches against a 1% limit | [Number sequences](number-sequence-outcome.md) |
| Does a half-step rule predict its confident mistakes? | Mixed: 31.7% predicted, 50% needed | [Half step](half-step-outcome.md) |

**A useful exception outside certification** (`empirical`, one model and one corpus): answers distilled from a model made a better
logic expert than document retrieval, with 29 of 31 on target and no off-topic leaks. It does not generalise beyond its stored
questions. See [EXPERTS.md](../EXPERTS.md).

## What we learned about method

1. **Choose the domain first.** Results came from domains small enough to check completely.
2. **Say how confident the model is.** 99.9% of plain copying's misses were where pythia-14m was under 50% confident. Always give
   the share left out: 86% in the number test. Confidence comes from the model, so a standalone program cannot use it to abstain.
3. **Confident is not correct.** At steps of 6 or more in the half-step test, 21% of pythia-1.4b's confident answers were wrong.
4. **Report rules against exact error.** One rule with 143 misses in 2.6 million says more than thousands of rules with none.
5. **Check that a test can be passed before running it.** Two copy studies had controls or measures that could not decide the
   question.
6. **Test a pattern on fresh data.** The half-step rule fitted 54 of 55 old mistakes and 32% of the new deciding ones.

## What is `open`, and what would justify restarting

| Line | Restart if |
|---|---|
| n-gram rules on real text | a different kind of rule beats the 10x set's coverage on validation text at the same error |
| Rules from inside the model | a method clearly beats the same search guided by answers alone, on a fully checkable task. So far: [17 against 14 of 30](internal-states-outcome.md), not enough, and [worse than answers](language-model-states-outcome.md) on a language model. Needs a different way of using states, or a setting where answers say little |
| Predicting mistakes | a new hypothesis is fixed in advance and tested on new formats; the present answers are now used up |
| Sparse features, Jacobian lens | the conditions in their own documents are met |
| A general method | one approach passes fixed criteria on two tasks that are not copying |
| Whole-model minimisation | it works first on a model built or trained to have a small known algorithm |

**Progress on that last row:** six studies so far: [small](planted-algorithms-outcome.md) and [larger](relational-rules-outcome.md)
vocabularies on public models, and [our own models](generated-programs-outcome.md) trained on generated programs. [Operations nobody
listed](unlisted-operations-outcome.md) failed twice (0 of 29, 11 of 23), then passed (25 of 27), though most of that batch's operations
resembled ones used in practice. [Functions written by people](people-written-functions-outcome.md) reduce the overlap worry but do not settle it. The
cleanest figure is the repeat batch: 25 of 32, and 21 of 28 among functions with no exact match in earlier work. Many are still close relatives of earlier ones, and
the language was widened using opened batches of the same collection. [Longer programs](internal-states-outcome.md): with better guidance the search reaches five
operations (17 of 30), except where a value table stands in the middle (0 of 8). That line of ever longer synthetic programs is finished.

**Decided on 2026-12-21:** this comes before the earlier plan to move to [Qwen3.5-4B](qwen35-4b-migration.md), which is on hold.
