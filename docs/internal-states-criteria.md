# Do a model's internal states help recover its program? Criteria

Written on 2026-12-22, before any test model was trained. The study has since run: see the [outcome](internal-states-outcome.md).

**Question.** Earlier studies found programs from a model's inputs and answers alone, up to three combined operations; [four and five mostly failed](generated-programs-outcome.md)
(7 and 2 of 30). Do the model's internal states add anything that inputs and answers do not give?

**Method, frozen with this file:** `py/recover_long_programs.py`.

1. Every chain of up to four steps is tried by brute force. This part is the same in all versions.
2. For longer chains, two-step results are ranked by a *guide*. The best 3,000 (then 20,000) are extended by one step, and the best 300,000 of those get any two last steps.
   The best 1,500 two-step results get any three last steps.
3. The guide scores a candidate intermediate result by how much of some states it explains beyond what the own token and place explain, either where it stands or moved elsewhere.

**Versions,** with identical code and budget:

| Version | What ranks the candidates |
|---|---|
| own | the model's own internal states |
| other | the states of the next model in the same set, trained on another program |
| unguided | random order |
| *answers* (reported only) | the model's answers, scored in the same way as states |

The fourth is not in the finish line. It tests the objection that late states only repeat the answers. *Other* and *unguided* cannot test that: they show only that
good guidance beats bad guidance. So, fixed now: the outcome must give the *answers* result beside the verdict, and may say that states add something
**beyond the answers** only if own recovers at least 7 more primary models than *answers*. Otherwise it must say this was not shown, whatever the verdict.

**Test models,** trained after this file is committed (`experiments/longer_programs/train_models.py`, group 1, five operations, 8,000 steps):

- *primary*: 30 programs from the generator without restriction;
- *placeable*: 30 whose value tables stand where the search can put them (about 30% of programs fail this);
- 30 random-weight controls: the untrained copies of the primary models; own states only.

None shares its behaviour with a development program. A planted program may have a shorter equivalent; such models stay in, for all versions.

**Recovered:** at most 100 clauses, 99.5% coverage, at most 0.1% mismatches with the model on 20,000 unseen sequences at 8 places, judged by `dl/equiv.dl`. Each search is run and judged once;
one that dies for lack of memory before a verdict is restarted unchanged.

**Finish line, on the primary set:**

- (a) own recovers at least 12 of 30;
- (b) own recovers at least 7 more than the better of *other* and *unguided*;
- (c) at most 1 of 30 controls is recovered.

All three: "states help". (a) and (c) only: "the search helps, the states do not". Otherwise: "fail". One round only.

**Stop early** if the run cannot finish in 24 hours, or fewer than 25 of the 30 primary models follow their program on 99.9% of cases.

**Development,** on 20 old unrestricted five-operation models, already opened in an earlier study: own 14, answers 12, other 5, unguided 4.
Own on all 30: 19. Own on 40 new models of the placeable kind: 33. Search budgets were chosen while looking at own only, then all versions were run without
further changes. That may favour own.
After a speed-up, own was repeated on the 20 with the final code: the same verdict on each. The other versions ran on the final code only.
Controls on development models: 0 of 6.

**Predicted for the primary set, of 30:** own 15 to 23, answers 13 to 22, other 4 to 11, unguided 3 to 9, controls 0. Predicted verdict: "states help", with no
advantage of 7 over *answers*.
