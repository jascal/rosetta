# Criteria: can one generic method recover small planted algorithms?

Written 2026-12-21, before the weights of any test host were downloaded. **Not run on the test hosts.**

**Question.** Is there a single, fixed procedure that takes an unknown small transformer and returns a short Datalog program,
checked against it? Earlier failures could not separate "the method is weak" from "no short program exists". Here one exists.

**Hosts.** [InterpBench](https://huggingface.co/cybershiptrooper/InterpBench): small transformers trained to contain a known
algorithm. Licence CC-BY-4.0.

| Use | Cases | How chosen |
|---|---|---|
| Development | 7, 13, 14, 21, 24 | their programs were already known here |
| **Test** | **15, 18, 19, 25, 26, 36** | every other published case with a vocabulary of 3 or 5 single symbols and more than one output class |

Test hosts were chosen from vocabulary, length and output size only. I have not read their programs or descriptions. From
output sizes one can guess a little: case 26 has 27 = 3^3 outputs.

## Method, frozen in this commit (`py/learn_feature_table.py`)

1. About 30 simple sequence features: tokens up to 3 places away, position, first, last and mirrored token, counts of each symbol
   and of the current token before, after and overall, and how many different tokens occur.
2. On a random tenth of the sequences (at least 100), try every set of one to three features as a lookup table. Keep only rows
   seen at least 3 times and wrong at most 0.1% of the time; otherwise abstain.
3. Among sets with at most 100 rows and near-best coverage, take the one with the fewest rows.
4. Write it as Datalog. An unmodified `dl/equiv.dl` checks it on **every** input, or on a fixed random 20,000 sequences for cases
   18 and 19, whose input spaces are too large. Only positions where the host's top probability is at least 0.5 count.

## Verdict for each host

| Grade | Rows | Mismatches among decided | Coverage |
|---|---:|---:|---:|
| **Complete** | at most 100 | at most 0.1% | at least 99.5% |
| **Partial** | at most 100 | at most 0.1% | at least 25% |
| No | anything else | | |

Partial exists because some programs define no output at some positions, where a host's answer is arbitrary.
A host is **set aside** if it is confident at under half its positions or gives one answer at 95% or more of them.

## Verdict for the study

| Verdict | Condition |
|---|---|
| **Pass** | at least 4 hosts complete or partial, at least 3 of them complete, **and** no random control graded above "no" |
| **Fail** | at most 2 hosts complete or partial |
| **Mixed** | anything else |
| **Not testable** | fewer than 4 hosts left after setting aside |

**Controls and comparison.** The same architectures with random weights, one per test host. The same search restricted to
nearby tokens and position, to show what the other features add.

**Afterwards, as description only:** read the planted programs and compare them with what was found.

**Consequence.** Pass: widen to larger vocabularies and to the hosts' internal steps. Fail or mixed: report which hosts fail and why;
any new feature needs new test hosts, because these will be used up.

## Development results

| Case | Grade | Features found | Rows | Coverage | Mismatches |
|---|---|---|---:|---:|---:|
| 7 | complete | count of the current token | 8 | 99.98% | 5 |
| 14 | complete | count of one symbol | 8 | 99.90% | 0 |
| 24 | complete | current token | 3 | 100% | 0 |
| 13 | partial | previous, current and next token | 37 | 90.1% | 0 |
| 21 | partial | current token, position, times seen before | 88 | 64.2% | 0 |
| random weights | no | | | 0.6% | |

- Abstention was added after a first version, without it, gave cases 13 and 21 errors of 2.8% and 11.3%.
- The feature list was written by someone who knew these five programs. That is why they cannot count as evidence.
- Case 13's host does not compute its stated program. The table describes what the host does.

## What a pass would not show

That the method scales to language models, that the table is how the host computes, or that it finds algorithms needing
more than three features or none of these. A table is a small program only because it has few rows.
