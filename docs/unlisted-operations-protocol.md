# Operations nobody listed: test and finish line

Fixed on 2026-12-21, before work on the new method.

**Question.** The [last study](generated-programs-outcome.md) recovered short programs when their operations were on the method's list,
and only 4 of 30 when one was missing. Can one fixed method recover programs whose operations its author has never seen?

## Blind test

A separate agent (another instance of the same Claude model, working alone) wrote 48 kinds of operation. It was told to make them natural, varied, sayable in one sentence and
not expressible as one step of the old method. It shuffled them at random into six batches of eight and reported nothing about their
content. **The method's author opens a batch only after its round has been judged.** Each batch is published once
opened. The file's SHA-256 is `7398da91033f61ba322c4fa5e9815ae31c2015b9b840b3f0967555156b06074d`.

Round r trains 30 fresh transformers on two-operation programs: one operation from batch r, one from the old generator, in alternating
order. Architecture and training inputs are as before; training is twice as long (8,000 steps).

## Finish line

- **Recovered** means the same as before: at most 100 clauses, 99.5% coverage and 0.1% mismatches against the model, judged by
  `dl/equiv.dl` on 20,000 unseen sequences.
- **Left out:** models solved by a table of single tokens, and models the *old* method (`py/compose_program.py` as merged in `33b0524`)
  already recovers. The latter do not need a new operation. Random-weight controls follow the same rule.
- **Success:** at least 70% of 20 or more remaining models recovered, and at most 5% of the remaining controls.
- **Stop:** three rounds with different ideas in a row under 70%, or all six batches used.

A model that learned its program badly still counts against the method. Fewer than 20 remaining models makes a round untestable.

After each round the batch's operations may be read and used for development. The next round uses the next batch.

## Known limits

- The operations come from the same family of language model as the method's author, so "independent" is only partly true.
- The known half of each program still comes from the old generator.
- Passing would show that the method's language covers what a person would call natural operations at this size. It would not show that
  it copes with arbitrary computation.
