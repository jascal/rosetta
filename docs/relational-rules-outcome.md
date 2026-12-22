# Outcome: larger vocabularies, 4 of 9 hard hosts recovered

Run once on 2026-12-21 under the [criteria](relational-rules-prereg.md) (method frozen in `fdb115f`; test weights downloaded
afterwards, test programs read only after judging).

**Registered verdict: mixed.** Nine of 24 test hosts were hard, and **4 of those 9 (44%)** are complete. A pass needed 70%; under 40%
would have been a fail. None of the 38 usable controls is complete. All 15 easy hosts are complete, which counts for nothing.

| Hard case | Planted program (read afterwards) | Result | Rows | Coverage | Mismatches | Tables only |
|---|---|---|---:|---:|---:|---|
| 93 | swap neighbours | **complete**, pointer | 20 | 100% | 0 | partial, 45% |
| 103 | swap neighbours | **complete**, pointer | 20 | 100% | 1 | partial, 45% |
| 45 | double the first half | **complete**, table | 99 | 100% | 0 | same |
| 82 | halve the second half | **complete**, table | 99 | 100% | 0 | same |
| 110 | insert zeros between tokens | partial, pointer | 19 | 88.9% | 0 | partial, 56% |
| 97 | divide by the maximum | partial, table | 59 | 98.6% | 14 | same |
| 63 | how many tokens are smaller | partial, table | 67 | 76.3% | 107 | same |
| 44 | how many tokens are larger | no | 70 | 72.6% | 206 | same |
| 124 | are all tokens equal | no | 81 | 34.0% | 2,162 | same |

About 20,000 sequences were judged per host. Where there are no mismatches and full coverage, the result is `proved` on those
sequences only.

A recovered program is short enough to read. Case 93: *at positions 0, 2, 4, 6 output the next token; at 1, 3, 5, 7 the previous one;
at 8 the current one.*

## Why five were missed (exploratory)

**One is a gap in the method.** Case 110 needs the token four places back at the last position. Pointers reach only three.

**In four, the host departs from its own program** on the unusual sequences in our mixture. Share of answers that break the planted rule:

| Case | Ordinary sequences | 4 symbols or fewer | Palindromes |
|---|---:|---:|---:|
| 44 | 0.007% | 3.8% | 0.9% |
| 63 | 0.019% | 5.9% | 1.7% |
| 97 | 0% | 0.8% | 0.3% |
| 124 | 3.1% | 28.2% | 12.1% |

For 44 and 63 the exact rule is one of the method's own features. It explains 98.7% and 98.0% of all their answers, but
the limit is 0.1% mismatches, so the method rightly refused it and settled for a long, poor table. These hosts have no short exact
program on this mixture that we know of. That is a fact about them, not a success of the method.

## How to read it

- **Pointer rules work.** Two swaps that tables could only half cover became 20-row programs. With development case 58, that is
  three.
- **"Known algorithm" depends on the inputs.** A network trained to follow a program follows it on inputs like its training data. The
  first study missed this because it could test every input over 3 to 5 symbols, where it was rarely a problem.
- **The method fails badly when nothing is exact.** Offered a rule that is 98.7% right, it returned 70 rows covering less. Reporting the
  best short rule *with its error* would be more useful, as the [copying result](confident-copy-outcome.md) also suggested.
- Cases 45 and 82 pass with 99 of 100 allowed rows. They are tables, not insight.

## Consequence

The criteria said to test any fix on the sealed reserve. That would not work: the reserve holds only hosts with one-way attention, and
all 14 of those tested here were easy. So this benchmark has no known supply of fresh hard hosts for us.

**Next:** train our own small transformers on randomly generated programs. That gives unlimited fresh hosts, a known training
distribution to test on, and control over difficulty. The method should first gain an "approximately right, with exact error" result and
pointers to any position.

```bash
python py/collect_sequence_host.py reference/benchmarks/interpbench_relational/hosts.json CASE WEIGHTS.pth HOST.npz     # torch
python py/learn_sequence_program.py HOST.npz OUT.json
```

Results, circuits, weight hashes and the hard hosts' answers: `reference/benchmarks/interpbench_relational/`.
