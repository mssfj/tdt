# TDT-v6.0: E31–E34

Created 2026-09-16 before new outcome measurements.

## Scope and inherited conditions
99,954 ternary weights, 16 linear layers, gain 0.5, A8 linear inputs,
pre-RMSNorm, FP32 residual, fixed layer scales; same MNIST split as v5.9.
No backpropagation, STE or latent continuous weights in experimental learners.
Official test is not loaded during development. Existing v5.9 test results are
historical, not a new holdout. Diagnostic data were previously used in E30;
these experiments are development diagnostics, not untouched generalization tests.

## E31: activation perturbation
Perturb individual examples' intermediate linear outputs with 16 independent
Rademacher directions, symmetric +/- finite differences, radius 0.01 or 0.05
of example output RMS (floor 0.1). Reuse prefix activations. Keep per-example
losses; estimate output sensitivity and project onto quantized layer inputs
using a local matrix product. This is a forward-only sensitivity estimate,
not C8 and not a claim of exact derivative through A8. Rank legal adjacent
ternary changes; test top 1 and top 8 globally and top 8 within a shared pool.
No activation gradients or autograd are used. All final candidates are judged
by exact ordinary sequential forward. Float sensitivity/activation storage is
counted as an architectural tradeoff, not an integer-only method.

## E32: structured candidates
Evaluate 16 symmetric pairs of legal adjacent changes plus stay. Row/column
masks change at most 8 weights; compare unstructured masks of equal size.
Same candidate and batch budget; no assumed low-rank property after clipping.
C8 diagnostic control: K16, b64, threshold4, k8, fresh counters, same layer.
Direct control: 16 coordinates, both adjacent alternatives plus stay, k1.
These standardized controls are not replay of v5.9 optimized final policies.

## E33: adaptive evaluation
Reuse E32 row/column candidates. Compare fixed B128, fixed B1024, and a
successive elimination heuristic in nonoverlapping B128 chunks up to1024.
Use paired losses against stay and retain candidates within 2 estimated SE
of the current leader; always retain stay. This is a heuristic, not a formal
anytime confidence guarantee. Use a separate training B128 final guard for
all candidates, reporting raw and guarded independent loss deltas.

## Diagnostic design and selection
Seeds 0,1,2; initial, early (3000), current-C8 plateau, fixed-STE best states.
Layers 0,7,14; four coordinate/probe repeats per state/layer/seed.
Seed0 uses diagnostic indices0:512; seeds1/2 use512:1024. Aggregate repeats
and layers within seed; never treat repeats as independent training seeds.
Record actual full-forward example calls, prefix/suffix layer-example work,
CUDA-synchronized seconds, changed weights and raw/guarded diagnostic delta.
E31 and E32 basic methods have at most 33 full-forward-equivalent B128
proposal work; common final guards are separately counted. This is a cost cap,
not a claim that suffix work and full work have identical realized cost.
E33 intentionally has a larger cap, compared to fixed1024 for savings.
All random seeds, checkpoint hashes, candidate deltas and probe settings saved.
Audit prefix/suffix reconstruction at all16 layers, exact single weight change
injection, output-layer analytic sensitivity check, legality, and no model
mutation. Freeze configurations before outcomes and snapshot source/hash.

## E34 gate
Before long training, examine guarded independent improvement per measured
second and per layer-example work, separately for early and plateau states.
Choose a method only if mean guarded improvement is positive at early states
in seed0 AND confirmation seeds1/2, and has better mean improvement/work than
both standardized C8 and direct controls. Report wall time separately.
If no candidate passes, record E34 as not advanced and diagnose why; do not
launch expensive long training merely to obtain a positive result.
If a method passes, freeze a training pilot with original common architecture,
seed0/1/2, equal wall-time checkpoints (30/120/600 seconds), validation-only
selection, fixed-STE and current-C8 controls. Publish any implementation
amendment before dependent outcomes. Historical timings are not replacements
for newly matched training comparisons. User requested starting this program;
no automatic git push authorization is inferred for v6.0.

## E34 implementation amendment (after diagnostics, before training)
E31-output-r0.05-k8 passed the gate and won seed0 ranking. The gate pools
initial and early states, which can be dominated by initial-state gains;
plateau/STE results remain separate and do not establish sustained learning.
Use B128, 16 directions, radius0.05, adjacent top8 changes across one layer,
cyclic layers0..15, separate fresh train B128 guard, fixed scales. Capture
proposal computations in CUDA Graphs for each layer; check eager/graph output
identity before training. No reverse-mode automatic differentiation.
Current-C8 control uses optimized v5.9 candidate engine, K256, B512, b128,
k16, threshold16, initial S0.02, EMA0.1, floor1e-5, reset each interval.
This is a fixed strong C8 configuration from scratch, not replay of the entire
v5.9 adaptive lineage. STE reuses v5.9 optimized fixed-scale implementation,
Adam lr0.003, B128, maximum100epochs and its existing LR/early-stop policy.
Measure actual loop wall time after Graph preparation; report preparation
separately for forward-only methods. Validate every ~5 seconds and at first
completed update crossing 30/120/600 seconds; disclose boundary overshoot.
Select checkpoint by validation loss. STE may finish before120/600 seconds;
report the completed result and actual cost, without fabricating additional
training. All methods use50k training,5k validation. No test evaluation.
Each learner runs in its own process; 3 seeds and no concurrent GPU jobs.
Save counters, example work, validation curve, best and last ternary weights.
E34 is a bounded pilot, not an assertion of convergence or a final v6.0 ceiling.
