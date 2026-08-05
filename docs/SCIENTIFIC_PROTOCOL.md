# Scientific Protocol

Binding rules for any study run on this platform. The preregistration for a
specific study (`docs/PREREGISTRATION.md`) instantiates them; it may tighten
them, never loosen them.

## 1. Foundational question

Can formally specified principles involving recursion, hierarchy, selective
attention, symmetry, cyclicity, constraint propagation or compositional geometry
produce neural architectures that outperform matched contemporary baselines on
reasoning, memory, planning or continual learning?

## 2. Conditions for a positive conclusion

All seven must hold. Any one failing means the result is reported as partial or
null.

1. The architecture improves a **preregistered** primary metric.
2. The result is statistically significant **after correction** across the
   declared family.
3. The improvement has a **meaningful effect size**, preregistered as a
   threshold, not chosen afterwards.
4. The result **replicates** across independent runs — a minimum of five seeds,
   more for cheap synthetic tasks.
5. The comparison **controls** for parameters, training tokens and compute.
6. **Ablations** demonstrate the formalised principle contributes causally.
7. The gain is **not explained** by additional depth, parameters, memory,
   training time or inference-time compute.

A null result is a valid scientific outcome and is reported with the same
prominence as a positive one.

## 3. Epistemic layer separation

Four layers, never collapsed:

| Layer | Content | Crosses the blind? |
|---|---|---|
| Observation | what a passage literally says, in a named edition | no |
| Interpretation | what named scholars take it to mean; dissent stored | no |
| Abstraction | a source-independent mathematical statement | yes |
| Implementation | a computational operator realising the abstraction | yes |

Rules:

- A translated English word is never treated as equivalent to a machine-learning
  term because the words resemble each other. "Attention" in a translation is
  not attention in a transformer, and the schema forbids asserting it is.
- Visual or geometric resemblance is not mathematical equivalence. FP-006 exists
  in the registry in a `challenged` state as a worked example of this failure
  mode being caught rather than shipped.
- Mathematical models are contemporary constructions inspired by selected
  structural readings. They are never presented as historical derivations.
- Where scholars disagree, all readings are stored with attribution. Confidence
  grades the *reading*, not the machine-learning hypothesis; the two are
  independent axes and a `low`-confidence reading may still yield a strong
  architecture (and vice versa).

## 4. Bias-reduction protocol

Two organisationally separated workflows.

**Textual Formalization Team** sees sources; produces structural annotations,
provenance records, confidence grades, alternative interpretations, and
source-independent mathematical schemas.

**Architecture Team** initially receives only codenamed schemas
(`registry.blind_view()`), with no tradition, school or passage attached.
Source-independence is machine-checked: any blind-crossing field containing
provenance vocabulary fails validation, so the boundary is enforced by the
software rather than by good intentions.

Provenance is revealed only after hypotheses and primary experiments are
preregistered. `registry.reveal()` refuses until a seal exists, and the seal
records the preregistration's hash, so editing the preregistration after the
fact is detected and the study is downgraded to exploratory.

## 5. Baselines and matching

Every experiment includes, where technically applicable: a standard transformer;
a recurrent or universal transformer; a current state-space (Mamba-family)
baseline; a memory-augmented baseline; a parameter-matched neutral architecture;
an architecture with the same additional compute but not the proposed principle;
and a randomly structured control at equal parameter count.

Matched or explicitly normalised: parameter count, training tokens, dataset,
optimiser, hyper-parameter search budget, hardware, training FLOPs, inference
FLOPs, maximum context, number of update steps.

Parameters and FLOPs cannot in general be equalised simultaneously against a
weight-tied model. The protocol's response is to build **both** matched
baselines and require the proposal to beat both. Budget searches round in the
baseline's favour.

A proposal tuned more than its baselines is not a result. The hyper-parameter
search budget is identical per architecture and declared in advance.

## 6. Benchmark program

Four tracks: **reasoning** (accuracy, generalisation to unseen complexity,
sample efficiency, compute-normalised accuracy, calibration); **memory** (recall
by context length, capacity, interference, retention, retrieval latency,
forgetting); **planning** (valid-plan rate, goal completion, optimality,
constraint violations, search cost, generalisation to unseen sizes);
**continual learning** (forward/backward transfer, forgetting, online
improvement, adaptation speed, final retained performance).

Benchmarks and their out-of-distribution splits are fixed when the task is
written, never selected after observing outcomes. Where a complexity axis
correlates with sequence length, the generator must decouple them and publish an
overlap report; a depth claim built on an OOD split that is merely longer is
reported as confounded.

## 7. Statistical protocol

See `docs/STATISTICAL_ANALYSIS_PLAN.md`. Summary of the binding parts:

- Preregister: primary architecture, benchmark, metric, minimum meaningful
  effect, seed count, exclusion criteria, test, correction, compute budget,
  stopping rule.
- Report: every seed, mean and median, standard deviation, 95% CI, absolute
  effect, standardised effect size, corrected p-value, training and inference
  compute, and every failed or divergent run.
- Correct with Holm (or another declared method) across architectures,
  principles and benchmarks.
- Never conclude from p-values alone.

## 8. Principle attribution

For any positive result, run all of: remove the principle; replace it with an
equal-compute neutral component; randomise the relevant structure; substitute a
wrong but similarly complex structure; vary principle strength and test
monotonicity; intervene on internal states at inference; and check that the
predicted failure mode appears when the principle is disabled.

The attribution report distinguishes correlation, necessary contribution,
sufficient contribution, interaction with other components, and unexplained
residual gain. A gain that survives every ablation is *not* attributed to the
principle — it is an unexplained residual, and saying so is the point.

## 9. Prohibited

Fabricating results. Prepopulating dashboards with invented numbers. Reporting a
single successful seed. Hiding failed experiments. Changing the primary metric
after viewing results. Tuning only the proposal. Selecting benchmarks after
observing outcomes. Treating visual similarity as mathematical equivalence.
Presenting inspiration as historical derivation. Claiming scientific validation
from a working user interface. Claiming commercial viability from benchmark
performance.

## 10. Scale discipline

Validate proposed inductive biases first on small, interpretable synthetic tasks
where mechanisms and failure modes can be measured. Do not begin with
billion-parameter language-model training. A result established at small scale is
reported as a result at small scale; extrapolation to larger scale is a separate
claim requiring separate evidence.
