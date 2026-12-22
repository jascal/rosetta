# Generated programs: levels, test models and finish line

Fixed on 2026-12-21, **before any work on the recovery method**. `py/generate_programs.py` and `py/train_program_hosts.py` are frozen with
this file. Neither they nor the finish line change in later rounds.

**Question.** Can one fixed method turn small transformers into short, readable Datalog programs, and how complex can a model's
algorithm get before the method breaks?

## Test models

A program maps 8 tokens (0 to 9) to 8 answers (0 to 9). It is a chain of operations, each rewriting the result of the one before.

| Level | Operations combined |
|---|---:|
| 1 | one |
| 2 | two |
| 3 | three |

There are nine kinds of operation: move, extreme, two kinds of count, sort, nearest, map, combine and choose. The last three need an
earlier result, so they never come first. The generator rejects a program if:

- the current token explains 98% of its answers,
- one answer makes up over 80% of them,
- dropping one of its operations changes under 2% of answers, or
- it behaves like a program already drawn, in any group.

One transformer is trained per program: 4 layers, width 128, 4 heads, attention in both directions, 4,000 steps. The training inputs are
half uniform tokens and half sequences drawn from 2 to 5 symbols.

Group 0 of each level is for development. **Group r is the test set of round r**: 30 fresh models per level, used once.

## Finish line

A model is **recovered** if the learned program has at most 100 clauses (rules plus facts), decides at least 99.5% of cases and disagrees
with the *model* on at most 0.1% of those decided. `dl/equiv.dl` judges 20,000 sequences at all 8 positions. The learner has seen neither
these sequences nor their answers, and the model was not trained on them.

**Left out,** for test models and controls alike: any whose answers a table of single tokens reproduces to that same standard. Nothing
else is left out. In particular, a model that learned its program badly still counts.

A level is **settled** when either

- at least 70% of 20 or more fresh models are recovered and at most 5% of the random-weight controls (one per test model), or
- three different ideas in a row have failed on fresh models, and the write-up says what is missing.

Unusual inputs (sorted, palindromic, one or two symbols) and approximate rules are reported separately and count for nothing.

## Known limits

- **The same author wrote the generator and the method.** The method may not import the generator or see any program, but its author knows
  the kinds of operation. A success shows that programs *of this family* can be recovered from behaviour. It does not show that
  arbitrary algorithms can.
- Judged sequences are ones absent from the training pool, so sequences of very few symbols are rarer among them than in training.
- Level 1 has few distinct programs, so there are only enough for five rounds.
