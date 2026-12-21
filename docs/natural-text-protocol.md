# Protocol: coverage of real text by frozen n-gram rules (pythia-160m)

Fixed 2026-12-21, before any test reference was computed. It carries out the [scope](natural-text-scope.md) and settles the
details left open there.

- **Data.** wikitext-103. Text is tokenized article by article and cut into 128-token windows that never cross an article;
  a shorter remainder is dropped. The answer at each position is pythia-160m's float32 greedy next token given the window so
  far. Training uses the first 12,352 / 37,056 / 123,520 windows of the training split (1x, 3x, 10x the pilot). Validation
  and test are used whole.
- **Rules.** The last 1 to 5 tokens map to the commonest training answer. The longest kept match decides; no match abstains.
- **Selection, on validation only.** Support is one of 3, 5, 10, 20, 30, 50, 100, 200, 500 and determinism one of 0.8, 0.85,
  0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 1. For each amount of text and each target, take the setting with the highest coverage
  whose validation disagreement is at most **4.5%** (for the 5% target) or **0.9%** (for the 1% target). The tenth held back
  allows for choosing the best of 81 settings.
- **Freeze.** Rules, settings, code and data hashes are committed before the test references are computed.
- **Judging.** Souffle runs the rules, and `dl/equiv.dl`, unmodified, produces the mismatch and abstention relations over every
  test context. Coverage is the share of contexts decided. Disagreement is mismatches divided by decided contexts. Intervals
  are 95%, from 10,000 resamples of whole articles.
- **Baseline.** The existing `models/pythia160m/circuits.dl` at temperature 1, taking its most likely token, given the last 32
  tokens of each context. It was built on 8-token windows, so this is a use outside its stated domain.

**Decision**, from the 10x rule set for the 5% target, using point estimates on test:

| Test result | Decision |
|---|---|
| Disagreement above 5% | error target missed; no extension |
| Coverage 10% or more | extend to the other three models |
| Coverage below 5% | this recipe plateaus on real text: stop adding n-gram rules |
| Otherwise | decide on the slope from 1x to 10x |

All results are `empirical`. Nothing is `proved` unless a rule set has no mismatch on its whole firing domain. A dry run of this
code was made on validation text, for the 1x rules only.
