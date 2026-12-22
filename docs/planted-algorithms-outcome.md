# Outcome: one generic method recovered six of six fresh planted algorithms

Run once on 2026-12-21 under the [criteria](planted-algorithms-prereg.md) (method frozen in `7113bb6`; `28f7d28` fixed only a
test). The test hosts' weights were downloaded afterwards.

**Registered verdict: mixed.** All six test hosts are complete with no mismatches, well above the four needed. But the criteria
also said no random control may be graded above "no", and one was. That control gives the same answer to every input, so a table
fits it trivially. The criteria set such hosts aside but did not say so for controls. The verdict stands as registered.

| Case | Features found | Rows | Coverage | Mismatches | What was planted (read afterwards) | Nearby tokens alone |
|---|---|---:|---:|---:|---|---|
| 15 | current token, position | 20 | 100% | 0 | twice the token minus its position | complete |
| 18 | count of the current token | 8 | 100% | 0 | rare / common / frequent | **no** |
| 19 | previous and current token | 12 | 100% | 0 | drop a token equal to the one before | complete |
| 25 | count of the current token, different tokens | 14 | 99.95% | 0 | the token's share of the sequence | **no** |
| 26 | current token, position | 27 | 100% | 0 | token repeated once per position | complete |
| 36 | current token | 3 | 100% | 0 | emoji to sentiment | complete |

- **Every table matches its planted program** wherever the program defines an output, checked by reading them.
- `proved`: cases 15, 26 and 36 on **every** input, and cases 18 and 19 on a fixed random 20,000 sequences. Case 25 has no mismatch
  on any input but leaves 81 of 177,147 contexts undecided.
- **Case 25 caught the host's own slip.** Its program needs only the count, but the host answers wrongly on 9 contexts with one
  rare pattern. The table abstains there.

## Checks beyond the criteria (exploratory)

- **All inputs for the two sampled hosts,** in Python, not Datalog. Case 19: 66,961,566 contexts, no mismatch. Case 18:
  17,578,125 contexts, **9 mismatches** and 45 undecided. So case 18's clean sample does not extend to every input.
- **60 more random-weight controls.** Six were constant. None of the other 54 was graded complete, but **14 were graded partial**, all on
  the small architectures of cases 26 and 36. "Partial" is therefore weak evidence, including for development cases 13 and 21. All
  six test hosts were complete, so their result does not rest on it.

## How to read it

- **This answers the question the study was for.** When a short program of this kind exists, a fixed method finds it from a tenth of
  the inputs and the checker confirms it. It is the first approach here to work on several unlike tasks.
- **The tasks are easy.** Four of six need only the current token plus its position or its neighbour. Cases 18 and 25 are the only
  ones that needed the counting features, and both use the same one.
- The hosts have 3 or 5 symbols and sequences of 4 to 14. Tables grow quickly with vocabulary, so nothing here shows the method would
  reach a language model.
- A table says what the host answers, not how it computes it.

**Next.** Larger vocabularies, where a table over tokens cannot be small and rules must use relations such as "same as" or
"greater than". That needs new features, so also new test hosts; these six are used up.

```bash
python py/collect_planted_host.py CASE WEIGHTS.pth HOST.npz        # torch; weights from huggingface.co/cybershiptrooper/InterpBench
python py/learn_feature_table.py HOST.npz OUT.json
```

Answers, tables, circuits and weight hashes: `reference/benchmarks/interpbench_planted/`. Extra checks:
`experiments/planted_algorithms/`.
