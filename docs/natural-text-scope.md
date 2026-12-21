# Scope: how much real text can short token rules cover?

Written 2026-12-21. A plan with a pilot, not a preregistration. Nothing here is certified. Model: **pythia-160m**.

## Starting point: no natural-text certificate exists yet for the four larger models

`models/*/CERTIFICATE.md` labels their results as historical `empirical` measurements. They were never replayed with the
current Datalog checker. pythia-160m has 299 n-gram rules for 300 windows, so that file is close to a lookup table of the
windows it was built from. This corrects the shorthand "certified on 300 windows".

## Pilot (`empirical`, exploratory)

References are the model's greedy next token in 128-token wikitext-103 windows: 1,581,056 training and 251,136 validation
contexts. Rules map the last 1 to 5 tokens to an answer, longest match first, and are kept by **support** (times seen) and
**determinism** (share of the commonest answer). **The test split has not been touched.**

| Rules kept | Number | Coverage of validation text | Agreement with the model |
|---|---:|---:|---:|
| all | 4,315,091 | 99.5% | 34.9% |
| support >= 3, determinism >= 0.8 | 48,638 | 12.2% | 82.9% |
| support >= 10, determinism >= 0.95 | 2,420 | 2.4% | 95.5% |
| support >= 30, determinism >= 0.99 | 211 | 0.8% | 98.5% |

- **More text helps slowly.** Going from 10% to 100% of the training text raises coverage at the third setting from 1.1% to
  2.4%, with agreement up from 94.5% to 95.5%.
- **Copying adds almost nothing here.** A copy rule needing 8 matching tokens covers 0.08% of contexts at 81% agreement.
  Requiring two agreeing sources gives 94% on 0.17%.
- **No setting was free of mismatches on unseen text**, so a clean `dl/equiv.dl` verdict over a fresh firing domain is not a
  realistic target for the rule set as a whole.

## Proposed study

**Question.** At a fixed error level, what share of unseen real text can a frozen, Souffle-only rule set decide, and does
more training text keep raising it?

1. **Collect** references on ten times more training text (about 16 million contexts, roughly 12 minutes of GPU time at the
   pilot's speed), plus the full validation split.
2. **Select** on validation only: one setting for at most 5% disagreement and one for at most 1%, at 1x, 3x and 10x text.
3. **Freeze** rules, settings and hashes in a commit before any test reference is computed.
4. **Judge once** on the wikitext test split, split by article. Souffle runs the rules and `dl/equiv.dl` does the counting:
   firing domain, mismatches and abstentions.
5. **Report** coverage and disagreement with 95% intervals resampled by article, because contexts in one article are not
   independent. The old 300-window rule file is scored the same way as the baseline.

**What each result may be called**

| Statement | Tag |
|---|---|
| Test coverage and disagreement rate, with interval | `empirical` |
| "This rule set agrees on this frozen test firing domain" | `proved` only if there are zero mismatches, over that finite domain |
| A single rule with no test mismatch | not promoted: with thousands of rules, some will be clean by luck |

**Decision rule.** Take the 10x rule set at no more than 5% test disagreement.

- Coverage of 10% or more: extend to the other three models.
- Coverage below 5%: record that this recipe plateaus on real text, and stop adding n-gram rules.
- In between: decide on the slope from 1x to 10x.

On the pilot's trend I expect a figure **below 5%**. The study would then mainly establish a measured limit, which the
project does not currently have.

**Left out:** copy rules (too rare here to matter), sampling temperatures other than greedy, and contexts longer than 128
tokens.

## Reproduce the pilot

```bash
python experiments/natural_text_pilot/collect.py REFS.npz      # GPU; needs datasets and transformers
python experiments/natural_text_pilot/score.py REFS.npz        # output kept in pilot.txt
```

Collection stops on a time budget (70 s of training text), so the exact number of contexts depends on the GPU.
