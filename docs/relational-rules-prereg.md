# Criteria: recovering algorithms over larger vocabularies

Written 2026-12-21, before the weights or programs of any test host were seen. **Not run on the test hosts.**

**Question.** The [first study](planted-algorithms-outcome.md) recovered six toy algorithms over 3 to 5 symbols as small tables. With 8
to 100 symbols, tables of tokens are no longer small. Can one fixed method still find short programs?

## Hosts

InterpBench cases with at least 8 symbols and more than one output, except 2, 3 and 11, which were already known here, and 90, whose
vocabulary could not be read automatically. The split was drawn at random before any program was read
([hosts.json](../reference/benchmarks/interpbench_relational/hosts.json)): all hosts with two-way attention outside development are in
the test group, plus 14 of the others.

| Group | Cases |
|---|---|
| Development (11) | 46, 51, 52, 58, 67, 71, 72, 73, 111, 123, 129 |
| **Test (24)** | 30, 37, 44, 45, 49, 55, 63, 64, 65, 70, 75, 82, 84, 85, 86, 93, 97, 101, 103, 104, 105, 110, 113, 124 |
| Reserve (32) | sealed for a later study |

Known beforehand about test hosts: vocabulary, length, output count and attention direction.

## Method, frozen in this commit (`py/learn_sequence_program.py`)

The learner sees 3,000 sequences and returns one of two kinds of program, whichever covers most with fewest rows:

- **Table:** up to three features determine the answer.
- **Pointer rule:** up to two features choose *which value to read* (a token, a maximum, a sorted position, a sum and so on) or a fixed
  answer, and one decoder maps values to answers. Example: "in the first half read the current token, otherwise the mirrored one".

New features compare tokens: larger or smaller, maximum, minimum, rank, sorted order, sums and differences. At most 100 rows,
abstaining on unreliable ones as before. Rows count the table, or the choices plus the decoder.

**Inputs.** About 23,000 sequences from a fixed mixture: 40% uniform; 30% from 2 to 4 random symbols; 10% each sorted up, sorted down
and palindromic. An unmodified `dl/equiv.dl` judges about 20,000 that were not used for learning, at positions where the host's
top probability is at least 0.5. The input spaces are far too large to check completely.

## Verdict

A host is **complete** with at most 100 rows, at most 0.1% mismatches among decided contexts and at least 99.5% coverage. "Partial"
(at least 25% coverage) is reported but **counts for nothing**: random networks reached it in the first study.

**Set aside,** for hosts and controls alike: confident at under half of positions, or one answer at 95% or more of them.

**Hard hosts decide.** Many cases just map each token to an answer, which a table of single tokens solves. A host is *hard* if that
table is not complete. Only hard hosts count.

| Verdict | Condition |
|---|---|
| **Pass** | at least 70% of hard hosts are complete, **and** at most 5% of the controls not set aside are complete |
| **Fail** | under 40% of hard hosts are complete |
| **Mixed** | anything else |
| **Not testable** | fewer than 5 hard hosts |

**Controls:** two random-weight networks per test host. **Comparison:** tables only. **Afterwards:** read the test programs and compare.

**Consequence.** Pass: move to hosts trained on natural-looking data, using the sealed reserve only for changes to this method. Fail or
mixed: read the failing programs, name what is missing, and test any fix on the reserve.

## Development results

- 10 of 10 usable hosts complete; case 129 is set aside because one answer dominates. Only cases 58 and 111 are hard.
- Tables alone: case 58 is partial (55% coverage), case 111 complete with 44 rows instead of 15.
- Controls: 0 of 18 complete; 4 more were set aside.
- **Weakness:** with two hard development hosts, most of the comparison features were chosen by general judgement, not experience.

A pass would not show that the program holds on every input, or that it is how the host computes.
