# Experiment index

Moved unchanged from the README on 2026-12-21, apart from link paths. For conclusions, read [FINDINGS.md](FINDINGS.md) first.

## Experiments and their drivers

| path | result |
|------|------|
| `py/benchmark_induction.py` | Grouped train/validation/test benchmark; Datalog copy admission, frozen artifacts, train-only n-gram baseline, and exact finite-domain certificates. [Results and replay](induction-benchmark.md). |
| `py/benchmark_guarded_copy.py` | Consensus copy guards with Datalog selection; freezes the firing domain before fresh test references. [Protocol and results](guarded-copy-benchmark.md). |
| `py/run_native_trace.py` | Preregistered native-neuron prior versus behavior/shuffled controls; frozen Souffle-only artifacts and retained failed certificates. [Completed experiment: no incremental certified coverage](native-trace-outcome.md). |
| — | Post-hoc mechanism analysis of that null: the feature-selection negative class held no negative controls, so the threshold extrapolated off-manifold and labelled all 18/18 train negatives trace-good. [Why run A degenerated](native-trace-diagnosis.md). |
| — | Operational handoff for run B: what is built and verified, the one open design decision, the exact collection commands, and the traps. Not evidence. [Handoff](native-trace-runb-handoff.md). |
| — | Run B, registered before any collection: negative-bearing selection split disjoint from signing, a plain signed-margin sum with no gate weighting, and a non-degeneracy gate that stops a uniform signature. [Preregistration](native-trace-prereg2.md). |
| `py/run_native_trace2.py` | Run-B input generator: fresh seeds 201/202/203 as select/sign/test, excluding every token shared with the historical datasets or run A. Committed inputs, not a hand-assembled artifact. [Inputs](../reference/benchmarks/qwen25_native_trace_b/protocol.json). |
| — | **Run B result: the gate passes and 31 circuits certify over nonempty firing domains — the first on the native-trace path — but the trace arm still adds zero incremental certified coverage and is strictly worse in raw coverage (96 vs 102). Zeroing the selected neurons flips nothing in 144 interventions.** [Outcome](native-trace-runb-outcome.md). |
| `dl/native_trace_runc_{plan,summary}.dl` | Run C's intervention plan and effect summary: the arms, the layer-matched random controls, the donor choice, the flips, and the hypothesis verdict, all in Datalog. |
| `py/run_native_trace3.py` | Run-C driver: fresh inputs disjoint from every prior dataset, a treatment fixed in advance from run B's frozen evidence, a plan frozen before the first intervention request, and a model-free replay of both queries. [Inputs](../reference/benchmarks/qwen25_native_trace_c/protocol.json). |
| — | Run C, registered before any collection: is the trace signature the copy mechanism? Group and cumulative ablation, scale-preserving and random controls, and write arms — with the decision rules fixed in advance. [Preregistration](native-trace-runc-prereg.md). |
| — | **Run C result: no. Across 2,394 interventions on 114 fresh contexts, not one copy-row answer changed — not with all nine treated coordinates zeroed at once, and not with another instance's values written over a copy row's. Yet those coordinates move the logits ~19× more than layer-matched random neurons, so they are on the model's path and still not the mechanism.** [Outcome](native-trace-runc-outcome.md). |
| `py/run_mlp_ablation.py` | Run D, whole-MLP ablation at the answer position: zeroing layer 0 flips 83/96 copy answers; the next largest are layer 23 (10/96) and layer 22 (8/96). Stage 2 (whole sequence) is planned and not run. [Status and deviation](native-trace-mlp-status.md). |
| `py/benchmark_copy_generalization.py` | Keeps the guard unchanged across fresh seeds, lengths, and distractors; Datalog reports strata and counterexamples. [Protocol and results](copy-generalization.md). |
| `py/run_copy_mechanism.py` | Layer-0 discovery: zeroing flips 83/96 copy answers, but exchanging same-final-token donor vectors preserves 96/96 and transfers no donor answer. [Outcome and replay](copy-mechanism-discovery-outcome.md). |
| `py/run_copy_prefix.py` | Short-suffix extension on baseline abstentions: all six development candidates fail exact equivalence; the strongest has 11 mismatches in 80 firing cases. No final test or incremental certified coverage. [Outcome](copy-prefix-development-outcome.md). |
| `py/run_copy_corruption.py` | Approximate-alignment discovery pilot: earlier query corruption preserves copying in 16/16 baseline-covered cases, but final-token corruption succeeds in only 1/8 baseline-uncovered cases. No faithful incremental coverage. [Outcome](copy-corruption-pilot-outcome.md). |
| `py/run_copy_longest.py` | Fresh source-competition study: the historical order effect does not generalize; all six longest-match/boundary variants fail. The strongest boundary variant makes 23 errors in 144 firing cases. [Outcome and replay](copy-longest-development-outcome.md). |
| `py/observe_copy_source.py` | Source-resolved diagnostics distinguish competing-source answers from absent-token outputs. Seven native explanations show both wrong-source patterns and literal-to-normalized output changes; heads 16/9 and 16/12 remain causal hypotheses. [Outcome](copy-source-diagnosis-outcome.md). |
| `py/run_copy_heads.py` | Frozen head deletions agree with PyTorch on 133/133 answers. Copy-head deletions affect one correct case; a competing semantic pair rescues a separate error. These are causal contributions, not an extracted rule. [Outcome](copy-head-ablation-outcome.md). |
| `py/run_copy_long_consensus.py` | Repeated consensus beyond the baseline's 12-token horizon still fails all six development candidates. The strictest has 3 mismatches in 64 firing cases. [Outcome](copy-long-consensus-outcome.md). |
| `py/diagnose_copy_prior.py` | A context-free prior alone performs poorly, but agreement with the two longest consensus variants has zero errors on 74/32 historical firing cases. This is a discovery hypothesis, not certified new coverage. [Outcome](copy-prior-pilot-outcome.md). |
| `py/run_copy_prior_guard.py` | Fresh development produces a clean 54-case finite certificate, but no candidate passes the registered admission gates. [Development outcome](copy-prior-guard-development-outcome.md). |
| `py/run_copy_prior_guard_trial.py` | The unchanged 32-token/two-source rule fails independent confirmation: 13 mismatches in 240 firing cases, all in its 96 incremental cases. Standalone execution and all eight query replays pass; fresh incremental certified coverage remains open. [Confirmation outcome](copy-prior-guard-confirmation-outcome.md). |
| `py/run_copy_head_exchange.py` | Answer-position donor patches transfer a different donor answer in 1/10 eligible directions for the copy pair and 2/10 for the joint copy/semantic patch, versus zero for matched controls. Only one joint transfer follows the literal edited target. These are localized causal effects, not an extracted circuit. [Outcome](copy-head-exchange-outcome.md). |
| `py/run_copy_head_factorization.py` | Both demonstrated joint donor-answer transfers survive substitution of values only at registered source-edit sites while recipient routing is fixed. Routing-only substitution transfers neither answer. All 372 interventions and A×V reconstruction/replay checks pass; a token-only implementation remains open. [Outcome](copy-head-factorization-outcome.md). |
| `py/run_copy_source_value_locality.py` | Bigram-derived values preserve 72/72 historical self-substitution answers, versus 59/72 for token-only values, but lose the sole literal donor-target transfer. This rejects promoting self preservation into a faithful lexical implementation. All 444 interventions and replay controls are retained. [Outcome](copy-source-value-locality-outcome.md). |
| `py/run_copy_source_value_windows.py` | Eight-token source values recover the demonstrated literal donor transfer and preserve 72/72 self answers, but differ from contextual donor patches on 2/72 outcomes. The 16-token cap contains the full causal prefix and is a control. All 588 interventions are retained; no new runtime circuit is certified. [Outcome](copy-source-value-windows-outcome.md). |
| `py/run_copy_value_readout.py` | Direct component readout emits a 4 KB Souffle-only categorical map, but copy-head maxima match only 3/12 historical model answers. Complete-vocabulary ranking and ten query replays pass; the output-rule hypothesis fails. [Outcome](copy-value-readout-outcome.md). |
| — | Next model target, per user steering: Qwen3.5-4B, after architecture-specific parity, memory and intervention preflight. [Migration gates](qwen35-4b-migration.md). |
| `py/qwen35_{stream,lazy,mlp}_reference.py` | Build-time Qwen3.5 reference paths: actual pinned 4B checkpoint passes 744,960 full-vocabulary logit comparisons and reset checks at about 821 MiB peak RSS. Reference MLP unit patches pass the separate gate below; localization and standalone extraction remain open. [Preflight](qwen35-reference-preflight.md). |
| `py/run_qwen35_probe_validation.py` | Actual-4B MLP unit patches pass independent-installation score parity, exact identity/cleanup, observation and applied-value checks. Both zero arms move logits but preserve argmax; no copy mechanism is inferred. Fresh 4B baseline/localization is next. [Outcome](qwen35-mlp-probe-outcome.md). |
| `py/run_qwen35_copy_inventory.py` | Frozen 300-context copy inventory with single/repeated sources, competing suffixes and paired edits; train-only behavior baseline ranking precedes held-out validation. All 300 development references collected and replayed; none of 12 frozen rules passes zero-error admission (5/96 train and 13/96 validation mismatches each). No new certified coverage. [Status and limits](qwen35-copy-inventory-status.md). |
| `py/run_qwen35_routing_mlp.py` | Qwen3.5 source-choice interventions: last-layer MLP donor exchange transfers the long-source answer in three selected forward contrasts, zero reverse; layer0 transfers none. All 78 references and 76 other queries replay. Empirical localization, no extracted-circuit certificate. [Results](qwen35-routing-mlp.md). |
| `py/run_qwen35_mlp_factor.py` | Final-MLP factorization: donor gate with target up values reproduces three forward rescues; donor up reproduces one. All reconstruction controls pass; 24 references and 14 queries replay. Empirical only. [Results](qwen35-mlp-factor.md). |
| `py/run_qwen35_sparse_gate.py` | Top32 final-MLP gate changes reproduce three selected forward rescues; matched random subsets transfer none. The shared two-neuron hypothesis fails; the remaining30 changes retain all three rescues. All 42 references and two queries replay. [Results](qwen35-sparse-gate.md). |
| `py/run_qwen35_gate_bisection.py` | Frozen adaptive sufficient-subset search finds singleton gate transfers at neurons603 and1765 in two contexts; the third stops at seven neurons. Context-specific empirical results, no standalone circuit yet. [Outcome](qwen35-gate-bisection-outcome.md). |
| `py/run_qwen35_gate_cross.py` | Cross-context tests reproduce both singleton discoveries exactly but neither generalizes to another contrast; the joint rescues only those same two cases. Retained negative result, no new circuit coverage. [Outcome](qwen35-gate-cross.md). |
| `py/run_qwen35_query_prior.py` | Query-only source preferences from one/four/full-query history fail to explain copying: the fixed diagnostic guard retains12 training mismatches at every history length. Retained counterexamples and corrected per-context counts. [Outcome](qwen35-query-prior.md). |
| `py/check_qwen35_recent_consensus.py` | Token-only long-consensus plus nearest-source agreement fails on10 of48 known development firings (0/24 train,10/24 validation). Complete failed `equiv.dl` evidence retained; no final collection for this candidate. [Outcome](qwen35-recent-consensus.md). |
| `py/run_qwen35_gate_readout.py` | Datalog weight/readout decomposition finds donor-directed pairwise contributions in all12 singleton substitutions, though only two flip the global answer. Build-time analysis, not a runtime circuit. [Scope and results](qwen35-gate-readout.md). |
| `py/run_qwen35_partial_prior.py` | Two-causal-unit isolated-query predictor improves four-token source agreement on known training data (44/144 errors versus58), but still has17/80 guarded mismatches. No admission or new certification. [Outcome](qwen35-partial-prior.md). |
| `py/run_qwen35_memory_kernel.py` | Source-conditioned two-unit memory mixtures all fail the fixed known-training guard (12 mismatches each). Nine association probes and retained typed-evaluation amendment; no candidate admitted. [Outcome](qwen35-memory-kernel.md). |
| `py/qwen35_attention_reference.py` | Build-time full-attention row/post-gate-vector observation and scalar substitution; tiny and actual4B parity/identity/cleanup tests pass. Instrument validation only. [Instrument scope](qwen35-attention-probe.md). |
| `py/run_qwen35_attention_profile.py` | All128 full-attention heads profiled on six known contrasts with exact score reproduction. Heads27/12 and27/10 shift toward the long source in all three pairs; subsequent exchange, factor and Q/K studies test those heads. Nine profile queries replay. [Profile](qwen35-attention-profile.md). |
| `py/run_qwen35_attention_exchange.py` | Head27/10 donor output transfers two selected forward answers;27/12 transfers one; their joint adds none. Matched random controls transfer zero with nonzero doses; identities exact. All42 references and two queries replay. [Outcome](qwen35-attention-exchange.md). |
| `py/run_qwen35_attention_factor.py` | Head27/10 routing-only and contextual-value-only substitutions each reproduce the same two forward rescues; output gate alone transfers none. All reconstruction controls pass; no standalone rule yet. [Outcome](qwen35-attention-factor.md). |
| `py/run_qwen35_attention_qk.py` | A single competing-successor key substitution within head27/10 reproduces both forward routing rescues; query-only transfers one. All reconstruction controls pass;36 references and15 queries replay. Contextual keys still require token-only extraction. [Outcome](qwen35-attention-qk.md). |
| `py/audit_qwen35_key_window.py` | Model-free replay of the frozen key-window test: windows of 4 or 16 tokens recover the competing-source key in 0/6 contrasts, the full prefix in 6/6. A token-only key rule remains open. [Outcome](qwen35-key-window-outcome.md). |
| `py/diagnose_copy_targets.py` | Controlled target substitutions cross prefix length, sequence length, and gaps to investigate copy failures. [Diagnostic protocol](copy-target-diagnosis.md). |

Later studies: [exhaustive copy](exhaustive-copy-outcome.md), [word weights](copy-word-weights-outcome.md), [attention swap](copy-attention-outcome.md), [additive test](copy-additive-outcome.md), [natural text](natural-text-outcome.md), [confident copying](confident-copy-outcome.md), [number sequences](number-sequence-outcome.md), [half step](half-step-outcome.md).

## Status — the T=0 ladder so far

**Certificate integrity update:** the historical measurements below are `empirical`. Exact certification now requires
an explicit nonempty domain with complete references. The canonical distributional path uses `dl/equiv_dist.dl` and
retains replayable, hashed evidence. Its proof is restricted to the supplied reference logits at the listed finite
temperature grid; it establishes neither an interval bound nor a bound on omitted model mass. Historical temperature
reports have been relabeled accordingly. See [certificate scope and replay](certificates.md).

**Run B gives the first nonempty model-equivalence domains on the native-trace path** (the
[guarded-copy benchmark](guarded-copy-benchmark.md) had already certified a 96-case domain): 31 learned circuits
certify at `nmiss=0 ∧ nuncov=0` over firing domains of 86–102 instances, with zero wrong answers on all 114 held-out
test contexts, and 108/108 replayed query verdicts preserved with the model absent. That is a result about the
minimization loop certifying, not about traces helping — the trace arm added zero incremental coverage over both
controls and was strictly worse in raw coverage. [Outcome](native-trace-runb-outcome.md).

**Run C then asks why that bridge did not close**, holding run B's nine coordinates fixed in advance and ablating
them as a group, cumulatively, and by writing other instances' values over a copy row's. Across 2,394 interventions
on 114 fresh contexts, no copy-row answer ever changed, while those coordinates moved the model's logits about
nineteen times more than layer-matched random neurons of the same layers. The signature is real and is not the
mechanism — so the bridge points at the wrong coordinates, and a better one has to be built from necessity-and-
sufficiency tests on a candidate mechanism rather than from ranking statistics over a fixed predicate library.
[Outcome](native-trace-runc-outcome.md).

The original four-model experiment reported **`nmiss=0 ∧ nuncov=0` in-domain** (T=0 / greedy), via the fieldrun-refs path for
the real models. Same generation budget (250×80, temp 0.8) so the comparison is fair; threx is the capped toy.

These historical loss figures are exploratory **empirical** measurements, not untouched final-test evidence:
the legacy selector uses its evaluation split to choose families. For an isolated final test, see the
[copy/induction benchmark](induction-benchmark.md): the synthetic copy control certifies 24/24;
the Qwen2.5-0.5B-Instruct copy hypothesis matches 22/24 and fails certification.

| model | params | corpus windows | rules | compression | params/rule | **historical split loss** |
|-------|------:|------:|------:|----:|----:|----:|
| threx (Threxian) | 21,632 | 360 | 151 | 58% | 143 | **12%** |
| stories260K | 260K | 13,911 | 7,921 | 43% | 33 | **47%** |
| stories15M | 15.2M | 15,264 | 10,890 | 29% | 1,395 | **63%** |
| stories110M | 110M | 18,124 | 12,959 | 28% | 8,452 | **62%** |

Three curves, all pointing the same way: as capacity grows, **compression drops** (less idiomatic), **params/rule
explodes** (more capacity beyond the recall skeleton), and **holdout generalization loss rises** (a pure n-gram cover
generalizes *worse* on bigger, more diverse models). The standout is **threx vs stories110M**: threx, which has one real
*computed* idiom (`THINGS[i+j]`), generalizes at **88%** (12% loss); the 110M model, captured as n-grams only,
generalizes at **38%** (62% loss). **The idiom is what generalizes** — direct evidence that closing holdout loss = better
idiom detection = a more substrate-transferable algorithm. That gap (the ~60% the n-gram cover can't generalize) is the
idiom research program, now with a score.

Next: more idiom **families** to attack that holdout gap. Detection is now **learned, not hand-coded** — `py/idiom_learn.py`
discovers idioms unsupervised and causally confirms them (select gate, compose, copy/induction so far); the open families
are agreement / delimiter-bracket / coreference. `proved`/`empirical`/`open` tags gate every claim.
