# Outcome: three combined operations recovered, four mostly not

Round 1, run once on 2026-12-21 under the [criteria](generated-programs-round1-prereg.md) and the
[finish line](generated-programs-levels.md) (method frozen in `d844a2e`, test models trained afterwards).

**All three levels are settled as successes.** The method breaks at four operations, and it depends on already having the right
operations in its language.

| Set | Models recovered | Random controls recovered | Median clauses |
|---|---:|---:|---:|
| Level 1: one operation | **30 of 30** | 0 of 30 | 2 |
| Level 2: two operations | **30 of 30** | 0 of 30 | 4 |
| Level 3: three operations | **28 of 30** | 0 of 30 | 5 |
| *Extra:* four operations | 7 of 30 | not run | 13 |
| *Extra:* five operations | 2 of 30 | not run | 14 |
| *Extra:* two operations, one unfamiliar | 4 of 30 | not run | 4.5 |

The finish line was 70% of models and at most 5% of controls. No model or control was left out. The extra sets were registered as not
counting. Of the 88 recovered models at levels 1 to 3, 83 match on every one of 160,000 judged cases: `proved` on those cases only. The
other five have a few mismatches, within the 0.1% limit.

A level 3 example, complete. The planted program was "smallest of this and the two before; count how many of those are larger; add the
token, modulo 10":

```prolog
s1(I,P,V) :- tok(I,P,C), V = min T : { tok(I,R,T), R>=P+(-2), R<=P+(0) }.
s2(I,P,V) :- s1(I,P,C), V = count : { s1(I,R,T), T>C, R>=P+(-2), R<=P+(0) }.
s3(I,P,V) :- s2(I,P,S), tok(I,P,X), V=(S+X)%10.
cdecide(I,V) :- query(I,P), s3(I,P,V).
```

## Where it breaks

- **The two level 3 misses** have a learned value table in the middle of the chain. This was the known gap.
- **Length.** The search stops at three steps (plus a table). The longer models it did recover mostly have a shorter equivalent, or end
  in a table. The limit is the search, not the models: all the four-operation models follow their programs on at least 99.9% of cases.
- **Vocabulary.** With only two operations, one of them missing from the language, recovery falls from 30 of 30 to 4 of 30. Three of the
  four have an equivalent in the language, such as "second largest of all" for sorted position 6; the fourth has one because the planted
  operation simplifies. The best approximate rules here agree with the model on 13% to 94% of learning cases.

## How to read it

- **This is a search result, not a discovery about transformers.** The method never looks inside the model. It finds a chain in a language
  whose author also wrote the generator. The unfamiliar set shows how much that matters: almost everything.
- **What it does show:** when a small model computes something the language can say in three steps, 4,000 examples of its behaviour
  are enough to find it in seconds, exactly, with no false finds among 90 controls.
- **These models are unusually clean.** Every level 1 to 3 model follows its program on at least 99.99% of judged cases, unlike the public
  benchmark models in the [previous study](relational-rules-outcome.md).

**Unusual inputs** (sorted, palindromic, one or two symbols), reported separately: 82 of the 88 recovered programs agree with their
model on all of them. The lowest agreement is 96.1%.

**Procedure note.** A time limit stopped the level 3 run before its last three controls. They were run afterwards with the same frozen
code; no model was judged twice.

## What is open

1. **Longer programs.** Trying every chain grows about 450-fold per step. Going further needs guidance, and the model's internal states are
   the obvious source: they may reveal an intermediate result, so that each half can be searched separately.
2. **Missing operations.** The method would have to learn new steps from examples rather than choose from a list.

The second matters more for real models, whose operations nobody listed.

```bash
python py/train_program_hosts.py 3 1 OUT_DIR                                # torch and a GPU
python py/compose_program.py RESULT.json OUT_DIR/host*.npz
```

Programs, circuits, results and the models' answers: `reference/benchmarks/generated_programs/round1/`. Weights are not stored (hashes
are); retraining on other hardware may give slightly different models.
