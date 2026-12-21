# rosetta

**Minimize a whole LLM into Datalog, provably faithfully.** rosetta takes the faithful Datalog transcription of a
model's forward pass (the *whole-model program*, emitted by [`fieldrun`](../fieldrun) `export --logic-whole`), and
reduces it to a small set of named, human-readable **circuits** — each one *certified equivalent to the model* by a
Datalog query, not by trust. The implementation is **Datalog first**: the rewrite rules, the equivalence proofs, and the
causal probes are `.dl` programs; Python only stages inputs and drives `souffle`.

The name is literal: a model and its logic are two languages for the same computation, and rosetta is the stone that
carries the same text in both — with a proof that the translation is exact.

## The thesis

> A trained model *is* an **algorithm**, and an algorithm is **substrate-free**. rosetta extracts that algorithm into a
> certified, legible Datalog form you can **re-run, rebuild, and re-learn in any substrate — and prove it's the same**.
> The weights ("thingies that do stuff") are one realizer; the algorithm is the invariant. We already demonstrate one
> substrate transfer: `circuits.dl` runs the model's behavior in **souffle alone — pure logic, no weights, no GPU** —
> with a Datalog certificate that it computes the same function.

The corollary that drives the research: capturing the algorithm needs the *computation*, not just the recall. An n-gram
rule transfers a lookup table; an **idiom** (the composed `i+j`, an induction/copy circuit) transfers a *generalizing*
circuit — the way the model itself generalizes. So **holdout generalization is the "how much of the algorithm did we
actually capture" metric**, and better idiom detection is what drives it toward a faithful, substrate-portable whole.
Two models with different weights that extract to the *same* `circuits.dl` are the same algorithm — an algorithmic
identity test, regardless of mechanism.

This is the minimization arm of the PIC **certified-compression loop** (`i-orca` verifies · `fieldrun` analyzes ·
`pil` learns · **rosetta minimizes**). See [`AGENTS.md`](./AGENTS.md) for how it wires in, and the tag discipline
(`proved` / `empirical` / `open`) every claim here carries.

## The pipeline (each stage Datalog-checked)

```
whole.dl  ──mine──▶  deterministic n-gram circuits      (retrieved / selected / structural)   grammar-blind
   │      ──localize▶ causal operand discovery           (ablate whole.dl, find what moves)     dl/ablate.dl
   │      ──discover▶ structure search over operands     (additive / copy / max … then certify)
   │      ──certify─▶ EXHAUSTIVE equivalence, in Datalog (dl/equiv.dl: nmiss=0 ∧ nuncov=0)      the certificate
   ▼
circuits.dl  +  CERTIFICATE.md         the minimized model, and the proof it equals the original
```

Two principles learned the hard way (in the fieldrun threx experiment that seeded this repo):

1. **The oracle is the faithful program, never the binary.** Equivalence is checked against `whole.dl` (faithful by
   construction), so verification is Datalog-vs-Datalog and needs no GPU or model runtime.
2. **Exhaustive beats sampled, and wildcards must be typed.** A sampled certificate is optimistic; `equiv.dl` checks
   *every* instance in the supplied domain. A free wildcard that looked sound under sampling failed at 23/31 — the
   honest rule was a *typed* wildcard. The certificate is the result of a Datalog query, so it cannot lie by omission.

## What's here

| path | role |
|------|------|
| `dl/equiv.dl` | **the keystone (live)** — multi-instance equivalence verifier; `certified()` iff `nmiss=0 ∧ nuncov=0` over the domain. Explicit nonempty domain; missing references fail certification. |
| `dl/equiv_dist.dl` | **distributional verifier** — finite-temperature checks against supplied reference logits; computes softmax, TV, coverage, and the verdict in Datalog. |
| `py/certificate.py` | Isolated verifier I/O, retained evidence with hashes, and model-free replay. |
| `py/benchmark_induction.py` | Grouped train/validation/test benchmark; Datalog copy admission, frozen artifacts, train-only n-gram baseline, and exact finite-domain certificates. [Results and replay](docs/induction-benchmark.md). |
| `py/benchmark_guarded_copy.py` | Consensus copy guards with Datalog selection; freezes the firing domain before fresh test references. [Protocol and results](docs/guarded-copy-benchmark.md). |
| `py/run_native_trace.py` | Preregistered native-neuron prior versus behavior/shuffled controls; frozen Souffle-only artifacts and retained failed certificates. [Completed experiment: no incremental certified coverage](docs/native-trace-outcome.md). |
| — | Post-hoc mechanism analysis of that null: the feature-selection negative class held no negative controls, so the threshold extrapolated off-manifold and labelled all 18/18 train negatives trace-good. [Why run A degenerated](docs/native-trace-diagnosis.md). |
| — | Operational handoff for run B: what is built and verified, the one open design decision, the exact collection commands, and the traps. Not evidence. [Handoff](docs/native-trace-runb-handoff.md). |
| — | Run B, registered before any collection: negative-bearing selection split disjoint from signing, a plain signed-margin sum with no gate weighting, and a non-degeneracy gate that stops a uniform signature. [Preregistration](docs/native-trace-prereg2.md). |
| `py/run_native_trace2.py` | Run-B input generator: fresh seeds 201/202/203 as select/sign/test, excluding every token shared with the historical datasets or run A. Committed inputs, not a hand-assembled artifact. [Inputs](reference/benchmarks/qwen25_native_trace_b/protocol.json). |
| — | **Run B result: the gate passes and 31 circuits certify over nonempty firing domains — the first on the native-trace path — but the trace arm still adds zero incremental certified coverage and is strictly worse in raw coverage (96 vs 102). Zeroing the selected neurons flips nothing in 144 interventions.** [Outcome](docs/native-trace-runb-outcome.md). |
| `dl/native_trace_runc_{plan,summary}.dl` | Run C's intervention plan and effect summary: the arms, the layer-matched random controls, the donor choice, the flips, and the hypothesis verdict, all in Datalog. |
| `py/run_native_trace3.py` | Run-C driver: fresh inputs disjoint from every prior dataset, a treatment fixed in advance from run B's frozen evidence, a plan frozen before the first intervention request, and a model-free replay of both queries. [Inputs](reference/benchmarks/qwen25_native_trace_c/protocol.json). |
| — | Run C, registered before any collection: is the trace signature the copy mechanism? Group and cumulative ablation, scale-preserving and random controls, and write arms — with the decision rules fixed in advance. [Preregistration](docs/native-trace-runc-prereg.md). |
| — | **Run C result: no. Across 2,394 interventions on 114 fresh contexts, not one copy-row answer changed — not with all nine treated coordinates zeroed at once, and not with another instance's values written over a copy row's. Yet those coordinates move the logits ~19× more than layer-matched random neurons, so they are on the model's path and still not the mechanism.** [Outcome](docs/native-trace-runc-outcome.md). |
| `py/run_mlp_ablation.py` | Run D, whole-MLP ablation at the answer position: zeroing layer 0 flips 83/96 copy answers; the next largest are layer 23 (10/96) and layer 22 (8/96). Stage 2 (whole sequence) is planned and not run. [Status and deviation](docs/native-trace-mlp-status.md). |
| `py/benchmark_copy_generalization.py` | Keeps the guard unchanged across fresh seeds, lengths, and distractors; Datalog reports strata and counterexamples. [Protocol and results](docs/copy-generalization.md). |
| `py/run_copy_mechanism.py` | Layer-0 discovery: zeroing flips 83/96 copy answers, but exchanging same-final-token donor vectors preserves 96/96 and transfers no donor answer. [Outcome and replay](docs/copy-mechanism-discovery-outcome.md). |
| `py/run_copy_prefix.py` | Short-suffix extension on baseline abstentions: all six development candidates fail exact equivalence; the strongest has 11 mismatches in 80 firing cases. No final test or incremental certified coverage. [Outcome](docs/copy-prefix-development-outcome.md). |
| `py/run_copy_corruption.py` | Approximate-alignment discovery pilot: earlier query corruption preserves copying in 16/16 baseline-covered cases, but final-token corruption succeeds in only 1/8 baseline-uncovered cases. No faithful incremental coverage. [Outcome](docs/copy-corruption-pilot-outcome.md). |
| `py/run_copy_longest.py` | Fresh source-competition study: the historical order effect does not generalize; all six longest-match/boundary variants fail. The strongest boundary variant makes 23 errors in 144 firing cases. [Outcome and replay](docs/copy-longest-development-outcome.md). |
| `py/observe_copy_source.py` | Source-resolved diagnostics distinguish competing-source answers from absent-token outputs. Seven native explanations show both wrong-source patterns and literal-to-normalized output changes; heads 16/9 and 16/12 remain causal hypotheses. [Outcome](docs/copy-source-diagnosis-outcome.md). |
| `py/run_copy_heads.py` | Frozen head deletions agree with PyTorch on 133/133 answers. Copy-head deletions affect one correct case; a competing semantic pair rescues a separate error. These are causal contributions, not an extracted rule. [Outcome](docs/copy-head-ablation-outcome.md). |
| `py/run_copy_long_consensus.py` | Repeated consensus beyond the baseline's 12-token horizon still fails all six development candidates. The strictest has 3 mismatches in 64 firing cases. [Outcome](docs/copy-long-consensus-outcome.md). |
| `py/diagnose_copy_prior.py` | A context-free prior alone performs poorly, but agreement with the two longest consensus variants has zero errors on 74/32 historical firing cases. This is a discovery hypothesis, not certified new coverage. [Outcome](docs/copy-prior-pilot-outcome.md). |
| `py/run_copy_prior_guard.py` | Fresh development produces a clean 54-case finite certificate, but no candidate passes the registered admission gates. [Development outcome](docs/copy-prior-guard-development-outcome.md). |
| `py/run_copy_prior_guard_trial.py` | The unchanged 32-token/two-source rule fails independent confirmation: 13 mismatches in 240 firing cases, all in its 96 incremental cases. Standalone execution and all eight query replays pass; fresh incremental certified coverage remains open. [Confirmation outcome](docs/copy-prior-guard-confirmation-outcome.md). |
| `py/run_copy_head_exchange.py` | Answer-position donor patches transfer a different donor answer in 1/10 eligible directions for the copy pair and 2/10 for the joint copy/semantic patch, versus zero for matched controls. Only one joint transfer follows the literal edited target. These are localized causal effects, not an extracted circuit. [Outcome](docs/copy-head-exchange-outcome.md). |
| `py/run_copy_head_factorization.py` | Both demonstrated joint donor-answer transfers survive substitution of values only at registered source-edit sites while recipient routing is fixed. Routing-only substitution transfers neither answer. All 372 interventions and A×V reconstruction/replay checks pass; a token-only implementation remains open. [Outcome](docs/copy-head-factorization-outcome.md). |
| `py/run_copy_source_value_locality.py` | Bigram-derived values preserve 72/72 historical self-substitution answers, versus 59/72 for token-only values, but lose the sole literal donor-target transfer. This rejects promoting self preservation into a faithful lexical implementation. All 444 interventions and replay controls are retained. [Outcome](docs/copy-source-value-locality-outcome.md). |
| `py/run_copy_source_value_windows.py` | Eight-token source values recover the demonstrated literal donor transfer and preserve 72/72 self answers, but differ from contextual donor patches on 2/72 outcomes. The 16-token cap contains the full causal prefix and is a control. All 588 interventions are retained; no new runtime circuit is certified. [Outcome](docs/copy-source-value-windows-outcome.md). |
| `py/run_copy_value_readout.py` | Direct component readout emits a 4 KB Souffle-only categorical map, but copy-head maxima match only 3/12 historical model answers. Complete-vocabulary ranking and ten query replays pass; the output-rule hypothesis fails. [Outcome](docs/copy-value-readout-outcome.md). |
| — | Next model target, per user steering: Qwen3.5-4B, after architecture-specific parity, memory and intervention preflight. [Migration gates](docs/qwen35-4b-migration.md). |
| `py/qwen35_{stream,lazy,mlp}_reference.py` | Build-time Qwen3.5 reference paths: actual pinned 4B checkpoint passes 744,960 full-vocabulary logit comparisons and reset checks at about 821 MiB peak RSS. Reference MLP unit patches pass the separate gate below; localization and standalone extraction remain open. [Preflight](docs/qwen35-reference-preflight.md). |
| `py/run_qwen35_probe_validation.py` | Actual-4B MLP unit patches pass independent-installation score parity, exact identity/cleanup, observation and applied-value checks. Both zero arms move logits but preserve argmax; no copy mechanism is inferred. Fresh 4B baseline/localization is next. [Outcome](docs/qwen35-mlp-probe-outcome.md). |
| `py/run_qwen35_copy_inventory.py` | Frozen 300-context copy inventory with single/repeated sources, competing suffixes and paired edits; train-only behavior baseline ranking precedes held-out validation. All 300 development references collected and replayed; none of 12 frozen rules passes zero-error admission (5/96 train and 13/96 validation mismatches each). No new certified coverage. [Status and limits](docs/qwen35-copy-inventory-status.md). |
| `py/run_qwen35_routing_mlp.py` | Qwen3.5 source-choice interventions: last-layer MLP donor exchange transfers the long-source answer in three selected forward contrasts, zero reverse; layer0 transfers none. All 78 references and 76 other queries replay. Empirical localization, no extracted-circuit certificate. [Results](docs/qwen35-routing-mlp.md). |
| `py/run_qwen35_mlp_factor.py` | Final-MLP factorization: donor gate with target up values reproduces three forward rescues; donor up reproduces one. All reconstruction controls pass; 24 references and 14 queries replay. Empirical only. [Results](docs/qwen35-mlp-factor.md). |
| `py/run_qwen35_sparse_gate.py` | Top32 final-MLP gate changes reproduce three selected forward rescues; matched random subsets transfer none. The shared two-neuron hypothesis fails; the remaining30 changes retain all three rescues. All 42 references and two queries replay. [Results](docs/qwen35-sparse-gate.md). |
| `py/run_qwen35_gate_bisection.py` | Frozen adaptive sufficient-subset search finds singleton gate transfers at neurons603 and1765 in two contexts; the third stops at seven neurons. Context-specific empirical results, no standalone circuit yet. [Outcome](docs/qwen35-gate-bisection-outcome.md). |
| `py/run_qwen35_gate_cross.py` | Cross-context tests reproduce both singleton discoveries exactly but neither generalizes to another contrast; the joint rescues only those same two cases. Retained negative result, no new circuit coverage. [Outcome](docs/qwen35-gate-cross.md). |
| `py/run_qwen35_query_prior.py` | Query-only source preferences from one/four/full-query history fail to explain copying: the fixed diagnostic guard retains12 training mismatches at every history length. Retained counterexamples and corrected per-context counts. [Outcome](docs/qwen35-query-prior.md). |
| `py/check_qwen35_recent_consensus.py` | Token-only long-consensus plus nearest-source agreement fails on10 of48 known development firings (0/24 train,10/24 validation). Complete failed `equiv.dl` evidence retained; no final collection for this candidate. [Outcome](docs/qwen35-recent-consensus.md). |
| `py/run_qwen35_gate_readout.py` | Datalog weight/readout decomposition finds donor-directed pairwise contributions in all12 singleton substitutions, though only two flip the global answer. Build-time analysis, not a runtime circuit. [Scope and results](docs/qwen35-gate-readout.md). |
| `py/run_qwen35_partial_prior.py` | Two-causal-unit isolated-query predictor improves four-token source agreement on known training data (44/144 errors versus58), but still has17/80 guarded mismatches. No admission or new certification. [Outcome](docs/qwen35-partial-prior.md). |
| `py/run_qwen35_memory_kernel.py` | Source-conditioned two-unit memory mixtures all fail the fixed known-training guard (12 mismatches each). Nine association probes and retained typed-evaluation amendment; no candidate admitted. [Outcome](docs/qwen35-memory-kernel.md). |
| `py/qwen35_attention_reference.py` | Build-time full-attention row/post-gate-vector observation and scalar substitution; tiny and actual4B parity/identity/cleanup tests pass. Instrument validation only. [Instrument scope](docs/qwen35-attention-probe.md). |
| `py/run_qwen35_attention_profile.py` | All128 full-attention heads profiled on six known contrasts with exact score reproduction. Heads27/12 and27/10 shift toward the long source in all three pairs; subsequent exchange, factor and Q/K studies test those heads. Nine profile queries replay. [Profile](docs/qwen35-attention-profile.md). |
| `py/run_qwen35_attention_exchange.py` | Head27/10 donor output transfers two selected forward answers;27/12 transfers one; their joint adds none. Matched random controls transfer zero with nonzero doses; identities exact. All42 references and two queries replay. [Outcome](docs/qwen35-attention-exchange.md). |
| `py/run_qwen35_attention_factor.py` | Head27/10 routing-only and contextual-value-only substitutions each reproduce the same two forward rescues; output gate alone transfers none. All reconstruction controls pass; no standalone rule yet. [Outcome](docs/qwen35-attention-factor.md). |
| `py/run_qwen35_attention_qk.py` | A single competing-successor key substitution within head27/10 reproduces both forward routing rescues; query-only transfers one. All reconstruction controls pass;36 references and15 queries replay. Contextual keys still require token-only extraction. [Outcome](docs/qwen35-attention-qk.md). |
| `py/audit_qwen35_key_window.py` | Model-free replay of the frozen key-window test: windows of 4 or 16 tokens recover the competing-source key in 0/6 contrasts, the full prefix in 6/6. A token-only key rule remains open. [Outcome](docs/qwen35-key-window-outcome.md). |
| `py/diagnose_copy_targets.py` | Controlled target substitutions cross prefix length, sequence length, and gaps to investigate copy failures. [Diagnostic protocol](docs/copy-target-diagnosis.md). |
| `dl/{ngram,induction,master}.dl` | **reference / legacy** hand-coded Datalog detectors — *subsumed* by the learner, which discovers these circuits unsupervised and inlines them into the emitted `circuits.dl`. Not on the live path. |
| `dl/primitives.dl` | **design reference** — the ILP primitive vocabulary (`prev_occ`, `at_offset`, `sum_at`, …) the learner composes over (implemented in Python, inlined when emitted). |
| `py/idiom_learn.py` | **the main tool** — unsupervised idiom learning (select / compose / copy-induction, causally confirmed) → `--emit` a runtime-independent `circuits.dl` + `run.dl` → `--certify` via `equiv.dl`. Model-general (CLI flags). |
| `py/probe_induction.py` | measure a model's copy/induction circuit, isolated from the n-gram confound (novel-repeat + causal perturbation). |
| `py/oracle.py` | model-oracle + `souffle` driver. Build-time refs come from `whole.dl` (small/pure), a `fieldrun` bundle, or a **resident `fieldrun --serve` server** (`serve_decide`, big models); runtime stays souffle-only. |
| `py/minimize.py` | the n-gram minimal-suffix cover + emit + certify (the memoization backstop the idioms sit on top of). |
| `py/make_corpus.py` | tokenize real text → `corpus.json` with the model's bundle tokenizer (needs the rosetta `.venv`). |
| `reference/threx/` | **the Rosetta Stone** — a tiny model fully worked: `whole.dl`, a certified `circuits.dl` (now from *learned* idioms), corpus, certificate |
| `models/` | real models (one dir each: `bundle.fieldrun.*` + `corpus.json` + emitted `circuits.dl` + certificate) |
| `tests/` | the certificate must stay clean on the reference model(s) |

## Quickstart

```bash
# learn idioms, emit a souffle-only circuits.dl, and prove it == the model — one tool, CLI-configured:
python3 py/idiom_learn.py 1400 8 reference/threx --emit --certify
#   → learned idioms + n-gram backfill; finite-grid Datalog checks and replayable evidence
# Add --crisp for exact argmax certification through equiv.dl.

# a real model (resident server oracle; bundle loads once):
fieldrun --bundle models/<m>/bundle --serve 8177 &        # build-time refs server
FIELDRUN_SERVE=8177 python3 py/idiom_learn.py 1000 8 models/<m> --emit --certify
```

The oracle compiles `whole.dl` to a native binary on first use (~140× faster than the souffle interpreter; needs `g++`);
for bundles it uses the resident `fieldrun --serve` server (`FIELDRUN_SERVE=<port>`).

## Scaling to real models: the fieldrun-refs path + resident server

For real models the build-time oracle is the **`fieldrun` binary**, not `whole.dl` (which is faithful but slow, and its
logic-export is rope-only). A model dir ships a `bundle.fieldrun.*` (`fieldrun convert --model <hf-id> --arch <rope|neox|
gemma4|…> --dtype int8`); the learner reads its argmax via `oracle`. This sidesteps both the dense-Gram wall and the
rope-only export, so the ladder is open to **any architecture fieldrun runs** (Llama/Qwen RoPE, Pythia NeoX, Gemma…).

- **Resident server, not subprocess-per-call.** A naive `fieldrun --bundle … --ids …` reloads the whole bundle every
  call — fatal for big models (a 1B int8 bundle is 1.2 GB). Instead run one **`fieldrun --bundle <stem> --serve <port>`**
  and point the oracle at it with `FIELDRUN_SERVE=<port>` (`oracle.serve_decide` → `POST /predict`). The bundle loads
  **once**; measured **0.11 s vs 1.78 s/call (16×)** on Llama-3.2-1B. The server is single-threaded but each forward uses
  all cores, so one resident server + internally-parallel forward is the right shape (no RAM blow-up, no oversubscription).
- **Runtime independence is preserved.** fieldrun is *build-time only* (computing the refs the circuits are certified
  against). The emitted `circuits.dl` runs in **souffle alone** — no fieldrun, no weights — via `run.dl`.

### whole.dl in parts (the purity path, the dense-Gram wall)

The `whole.dl` route — the model's forward pass *as Datalog* — remains the showcase/purity path for small models. A
whole.dl is ~99.96% **weights-as-facts** and ~0.04% rules (stories260K: 261,092 fact lines vs 116 rules). Two
consequences, and the fixes:

- **facts-as-data, not facts-as-code** (`py/split_facts.py`): inline facts make souffle re-parse the weights every call
  and make `souffle -c` inline them into a giant `.cpp` (a 261k-fact model → a 106 MB `.cpp` that g++ chokes on). The
  splitter rewrites whole.dl into a tiny `forward.dl` (the rules + an `.input` per weight relation) plus
  `weights/<relation>.facts` data modules. souffle then bulk-loads weights as data and compiles only the rules.
  Measured: **~0.4 s/call vs ~30–60 s** for the 261k-line inline form. The oracle does this automatically.
- **the dense-Gram wall** — embed/unembed are `vocab × d` facts; `emit_whole` refuses above ~4M. Decompositions that
  *preserve* faithfulness (each carries a Datalog-checkable bound): **corpus-restricted embed** (emit only rows for
  tokens the corpus uses — exact for a fixed corpus, the biggest win for minimization); **tiled unembed with per-block
  rank-1 certificates** (a block whose best-possible logit can't beat the leader is provably elided — `--shortlist` is
  the 1-block case); **low-rank `U≈A·B` with a certified residual bound**; **hierarchical coarse-to-fine argmax**. These
  are emitter changes (a `fieldrun` branch + PR) and are what unlock full-vocab real models.

## License

[Apache License 2.0](./LICENSE).

## Status — the T=0 ladder so far

**Certificate integrity update:** the historical measurements below are `empirical`. Exact certification now requires
an explicit nonempty domain with complete references. The canonical distributional path uses `dl/equiv_dist.dl` and
retains replayable, hashed evidence. Its proof is restricted to the supplied reference logits at the listed finite
temperature grid; it establishes neither an interval bound nor a bound on omitted model mass. Historical temperature
reports have been relabeled accordingly. See [certificate scope and replay](docs/certificates.md).

**Run B gives the first nonempty model-equivalence domains on the native-trace path** (the
[guarded-copy benchmark](docs/guarded-copy-benchmark.md) had already certified a 96-case domain): 31 learned circuits
certify at `nmiss=0 ∧ nuncov=0` over firing domains of 86–102 instances, with zero wrong answers on all 114 held-out
test contexts, and 108/108 replayed query verdicts preserved with the model absent. That is a result about the
minimization loop certifying, not about traces helping — the trace arm added zero incremental coverage over both
controls and was strictly worse in raw coverage. [Outcome](docs/native-trace-runb-outcome.md).

**Run C then asks why that bridge did not close**, holding run B's nine coordinates fixed in advance and ablating
them as a group, cumulatively, and by writing other instances' values over a copy row's. Across 2,394 interventions
on 114 fresh contexts, no copy-row answer ever changed, while those coordinates moved the model's logits about
nineteen times more than layer-matched random neurons of the same layers. The signature is real and is not the
mechanism — so the bridge points at the wrong coordinates, and a better one has to be built from necessity-and-
sufficiency tests on a candidate mechanism rather than from ranking statistics over a fixed predicate library.
[Outcome](docs/native-trace-runc-outcome.md).

The original four-model experiment reported **`nmiss=0 ∧ nuncov=0` in-domain** (T=0 / greedy), via the fieldrun-refs path for
the real models. Same generation budget (250×80, temp 0.8) so the comparison is fair; threx is the capped toy.

These historical loss figures are exploratory **empirical** measurements, not untouched final-test evidence:
the legacy selector uses its evaluation split to choose families. For an isolated final test, see the
[copy/induction benchmark](docs/induction-benchmark.md): the synthetic copy control certifies 24/24;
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

## Frontiers (revisit later)

- **Temperature: one rule set, T parameterized at query time.** The canonical emitter carries top-K logits per rule
  and computes `softmax(logits/T)` in Souffle for positive T. It emits a probability relation; it does not itself sample.
  The crisp emitter handles exact argmax. Learned compose/select idioms can carry distributions; copy/induction remains
  a point-mass fallback. Routing still uses hard priority guards.
  - **proved only over stated inputs:** `dl/equiv_dist.dl` checks TV against the supplied reference logits at the lower
    endpoint, midpoint, and upper endpoint. The certificate retains these exact temperatures and input facts.
  - **empirical:** historical threx experiments reported max TV ≤ 0.016 at T=0.5/0.75/1.0. These three measurements
    establish neither a continuous interval bound nor the correctness of an uncertified symbol rendering.
  - **open:** certified interval bounds, omitted-mass bounds for fieldrun `/topk`, symbol-form certification, and a
    justified weighted mixture of idioms. The current top-K endpoint is available but carries no tail certificate.
- **Non-n-gram circuit detectors** beyond `ngram.dl`/`induction.dl` — agreement, delimiter/bracket-matching, coreference
  — to capture the long-order tail that recall can't. params/rule grows with model size precisely because that tail does.
- **Recursive reasoning depth ladder:** [`docs/RECURSION_LADDER.md`](docs/RECURSION_LADDER.md) specifies novel
  graph paths, paired edge perturbations, per-budget model measurements, and a standalone recursive Datalog
  reachability circuit. A Datalog search selects that rule from a bounded candidate library on training graphs
  and checks it on held-out graphs. The first model run covers depths 1–5 with three one-pass baselines and
  budget sweeps for LoopFormer, HRM-Text, and a maze-trained TRM on maze-encoded undirected graphs; none is
  equivalent to the recursive rule on the tested domain. Arbitrary directed graph input remains open for TRM.
- **Runtime input ergonomics**: a JSON / quoted-CSV input adapter so `circuits.symbols.dl` runs on contexts containing
  control-char tokens (tab/newline); `<0xNN>` rendering for byte-fallback tokens in the lexicon.
- **The learning-curriculum (time axis).** Run rosetta over a model's **training checkpoints**. The conjecture — *learn
  n-grams first, then progressively more abstract/tight circuits on top* — makes concrete predictions: early steps →
  low effective order, behavior ≈ the n-gram cover, **high** holdout loss (memorizing); later → idiom structure appears,
  holdout loss **drops**, the induction detector starts firing — with the induction *phase transition* showing as a
  sudden holdout-loss drop at a specific step. rosetta + the detectors are the instrument to *watch* the curriculum, with
  certificates. (Size axis = this Status ladder; temperature axis = above; this is the time axis.)
- **Substrate transfer / re-learning.** Because the extracted algorithm is certified and substrate-free, it can be
  re-instantiated *or re-trained* in another substrate (silicon, a rule engine, a smaller/native model) and **re-certified
  against the same spec** (`equiv.dl`) — verifiable distillation against the *algorithm*, not black-box input→output
  matching. Precondition: low holdout loss (the real algorithm captured, not just a lookup table). This is the link to
  the rest of the PIC program (`fieldrun` circuit-identity, `sae-forge` re-forging, `pil` learning).
