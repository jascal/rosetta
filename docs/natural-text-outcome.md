# Outcome: frozen n-gram rules on real text (pythia-160m)

Judged once on 2026-12-21 under the [protocol](natural-text-protocol.md). Rules were frozen in `ecff81f` before any test
reference was computed. All results are `empirical`; every rule set has mismatches, so nothing here is `proved`.

**Decision: stop adding n-gram rules.** The deciding rule set covers **4.84%** of the wikitext-103 test split, below the 5%
line, with 4.63% disagreement.

## Results: 282,240 test contexts

Souffle ran the rules and `dl/equiv.dl` counted mismatches and abstentions. Brackets are 95% intervals from resampling
articles.

| Training text | Target | Rules | Coverage | Disagreement |
|---|---|---:|---:|---:|
| 1x | at most 5% | 844 | 2.32% [2.19, 2.46] | 4.36% [3.62, 5.13] |
| 3x | at most 5% | 8,762 | 3.33% [3.16, 3.51] | 4.77% [4.09, 5.54] |
| **10x** | **at most 5%** | **16,280** | **4.84% [4.61, 5.07]** | **4.63% [3.92, 5.34]** |
| 1x | at most 1% | 72 | 0.51% [0.46, 0.56] | 0.84% [0.39, 1.44] |
| 3x | at most 1% | 275 | 0.74% [0.69, 0.80] | 1.00% [0.58, 1.47] |
| 10x | at most 1% | 1,370 | 1.10% [1.00, 1.21] | 0.74% [0.42, 1.10] |
| existing `circuits.dl` (300 windows) | none | 299 n-gram + structural | 27.37% [26.80, 27.99] | **71.87%** [70.15, 73.53] |

1x is 1,581,056 contexts. The 3x rule set for the 1% target just missed it on test (1.004%).

## How to read it

- **The decision was close.** The coverage interval includes 5%, and the same rules covered 5.007% of validation text. The
  protocol uses the point estimate, so the decision stands, but the data do not show that true coverage is below 5%.
- **"Plateau", the protocol's word, does not describe the curve.** Coverage roughly doubled from 1x to 10x and showed no sign
  of levelling off. What the study shows is that growth is slow for its cost: ten times the text and 19 times the rules
  bought 2.5 points. Coverage at larger scales is `open`.
- **It clearly missed the 10% bar** for extending to the other models.
- **The existing pythia-160m rule file is not a description of the model on real text.** Where it answers, it is wrong
  72% of the time. It was built on 300 windows of 8 tokens, so this is outside its stated domain.

Limits: one model, one corpus of encyclopedia text, greedy answers, suffixes of up to 5 tokens, contexts up to 128 tokens.
Other kinds of rule were not tested.

## Files and rerunning

`reference/benchmarks/pythia160m_natural_text/` holds the freeze, the six rule sets, the validation grid, the model's test
answers and `test_report.json`. Tokens and training answers are regenerated, not stored (about 130 MB).

```bash
python py/collect_natural_text.py train DATA --windows 123520        # GPU
python py/collect_natural_text.py validation DATA
python py/collect_natural_text.py test DATA --frozen reference/benchmarks/pythia160m_natural_text/frozen.json
python py/run_natural_text.py judge DATA reference/benchmarks/pythia160m_natural_text test
```

SHA-256 of the test inputs used: answers `test_0000000.npy` `0d91a968...6157b3`, tokens `test_tokens.npz` `b82f4581...ded14ba`.
