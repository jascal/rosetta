# Functions written by people: test and finish line

**Ended 2026-12-22: [success in round 3](people-written-functions-outcome.md).**

Fixed on 2026-12-22, before the functions were fetched or translated.

**Question.** The [last study](unlisted-operations-outcome.md) recovered 25 of 27 models with a sealed operation, but the operations came from
a language model, and most of them had also turned up in practice. Does the same method work on functions people wrote for another purpose?

**Source.** The 250 list functions Joshua Rule designed to study how people learn rules, as published in BIG-bench
(`bigbench/benchmark_tasks/list_functions/README.md`, Apache-2.0). All of them are used; nobody picks.

## From a list function to a test model

- A separate agent translates every function literally. It adjusts nothing to make a function more suitable. The method's author sees none of
  the functions until a batch is judged. The author, a language model, may well have met this public collection in training, which weakens the blinding; it was not looked up for this study.
- Input: 8 values from 0 to 9. The output list is cut to 8 values and filled up with 0; each value is replaced by its last digit.
- A script (`prepare.py`) then drops functions that this setting makes trivial: each place's output follows from its own value at least 99.5% of
  the time, or the outputs equal those of an earlier function at least 99.5% of the time. The rest are shuffled by a fixed seed into batches of 40.
- One transformer is trained per function, on that function *alone*: a whole function by a person often already combines several steps. This differs from
  the last study, which joined a sealed operation to a known one. Architecture, inputs and 8,000 training steps are unchanged.

## Finish line

- **Recovered** and **left out** are defined as [before](unlisted-operations-protocol.md): at most 100 clauses, 99.5% coverage and 0.1% mismatches against the
  model on 20,000 unseen sequences, judged by `dl/equiv.dl`; models solved by a single-token table or by the old method do not count.
- **Known before:** a function whose outputs equal those of an operation in the practice sets or in opened batches 1 to 3, on all of 3,000 random
  inputs. This is computed and committed *before* judging.
- **Success:** at least 70% of 20 or more remaining models recovered, the same 70% among those *not* known before (if at least 15), and at most 5% of 30 random-weight controls.
- **Stop:** success, or three rounds in a row under the line, or no full batch left. After each round its functions may be read and used for development.

**Round 1** uses the method of the last study *unchanged* (`py/recover_expressions.py` as merged in `5ed2542`), so nothing can have been fitted to this
source. **Prediction:** 35% to 65% recovered. **Result:** [fail, 17 of 32](people-written-functions-outcome.md).

## Locked before round 1

- All 250 functions were translated; each reproduces its 32 published examples. For 10, the published examples contradict or go beyond the one-line text, and
  the examples were followed. 17 have inputs that neither settles; there the most literal reading was taken.
- Filter: 250 functions: 56 trivial here, 30 repeated, 164 kept, 4 full batches.
- Known before, batch 1: 686 earlier operations; 0 of 40 functions equal one of them (flags per model: `reference/benchmarks/people_written_functions/round1_known_before.json`).
- SHA-256 of the translation: `57a96ed46dcc67f6c4d50d0f577cee6167238eb526bb4dead4728610a1dc0bdc`; of the shuffled list: `48b926de033b984027c8bd904fdf63e3ab04a752b239a3435f11e8f0d85f9109`. Both files are published once the study ends; opened batches with each round.
