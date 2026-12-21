# Outcome: these weights-only scores do not predict which words break copying

Run 2026-12-21 under the [preregistration](copy-word-weights-prereg.md), pushed before any score was computed.
**Verdict: both roles fail at the development stage, so this route is closed for these five scores** (`empirical`).

Mean Spearman correlation with miss rate on the 80 development words. The bar to continue was 0.3.

| Score | Current word | Copied word |
|---|---:|---:|
| Direct margin from the embedding | 0.06 | **0.09** |
| Direct margin after the layer-0 MLP | **0.08** | 0.07 |
| Unembedding overlap | not a candidate | 0.00 |
| Token-id baseline | -0.16 | 0.03 |

- No score is consistent across the three steps. For example, the layer-0 margin for the current word gives -0.31, 0.31 and
  0.23.
- The target itself is stable: one-word guards learned on 10% of sequences made 0.018% errors on the rest
  ([earlier result](exhaustive-copy-outcome.md)). So the failure is unlikely to be noise in the miss rates.
- **The fresh words were not run**, as the preregistration requires. The host has not been queried on them, so they remain
  available. Their scores were computed and stored, and must not be used to choose a later score. The `sweep` and `judge`
  stages of the script have therefore never been exercised.
- The first attempt stopped with an attribute error before computing any score. The fix changed only how the unembedding is
  looked up. The formulas were then checked against the model's own activations on arbitrary, non-study tokens.

**Not shown:** that the weights cannot explain the pattern. All five scores ignore attention, and copying is an attention
computation. Whether word risk comes from how well a word is matched and moved by attention is `open`.

```bash
python py/run_copy_word_weights.py develop STUDY_DIR
```

[Per-step correlations, choices and hashes](../reference/benchmarks/pythia14m_copy_word_weights/frozen.json).
