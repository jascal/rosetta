# Outcome: the registered label is "not attention", with a control that proved too strict

Run 2026-12-21 under the [preregistration](copy-attention-prereg.md). The code was committed (`9b94e79`) before any swap was
run. Everything here is `empirical`.

**Registered verdict: "Not attention".** Net repair from swapping both weights and values is 0.43 (0.37 with words equal),
below the required 0.5. Both weightings and two of three steps agree.

| All steps, contexts equal | Where | What | Both |
|---|---:|---:|---:|
| Repair with a donor that copied correctly | 0.59 | 0.62 | **0.81** |
| Repair with a donor that failed | 0.32 | 0.37 | **0.38** |
| Net | 0.26 | 0.26 | **0.43** |
| Break rate, reverse direction | 0.20 | 0.13 | 0.46 |

By step, net repair for Where / What / Both:

| Step | Contexts used | Net | Label |
|---|---:|---|---|
| name to colour | 18,085 | 0.17 / 0.24 / 0.40 | not attention |
| colour to animal | 2,095 | 0.09 / 0.23 / -0.05 | not attention |
| animal to place | 5,208 | 0.65 / 0.30 / 0.75 | wrong place (mixed with words equal) |

## How to read it

**The label should not be read as "attention does not matter".** Swapping all earlier-token attention repairs 81% of misses.
Only the other 19% fits the registered gloss, that the current word's own path is to blame.

The label comes from subtracting the failed-donor rate, and that control was badly chosen. It was meant to measure harmless
disturbance. But a failed donor has a different current word, and its attention often works once moved: in colour to animal it
repairs 97% of misses. That left a highest possible net of 0.03 there, and 0.62 overall, so the 0.5 bar was partly or wholly
out of reach. This is a flaw in the preregistration, found after the run. The verdict is reported as registered, not revised.

**What the data do show:**

- Failure usually belongs to a **combination** of current word and context. The attention state of a failed context often
  copies correctly when paired with another current word.
- Where and What contribute about equally overall. No single "wrong place" or "weak signal" account covers all three steps.
- Animal to place looks different: attention weights matter most there.

**Exploratory, no control applied:**

- Layer 3 matters most when one layer is swapped alone: 43% repaired by its weights, 41% by its values.
- Two layer-3 heads, 3/1 and 3/3, put about 95% of their attention on the correct earlier copies even when copying fails,
  against about 97% when it succeeds. So the main copying heads mostly look in the right place.

## Checks and exclusions

- The last-position rerun matched the host within 0.00005 on 54,652 contexts, with no wrong answers.
- 1,938 misses had no failed donor and were excluded. 1,706 of them are in colour to animal, 45% of that step, so its
  figures describe a selected part.
- The three donor draws agree within 0.01.
- Interpretation fixed before the run: "own" weights are the recipient's unpatched ones, held constant in every arm.

The 80 fresh words remain unused. No certified coverage was added.

```bash
python py/run_copy_attention_swap.py check OUT_DIR   # then: run
```

[Verdict](../reference/benchmarks/pythia14m_copy_attention/verdict.json) ·
[checks](../reference/benchmarks/pythia14m_copy_attention/check.json)
