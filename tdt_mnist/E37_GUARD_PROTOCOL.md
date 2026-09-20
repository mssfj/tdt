# E37a: paired guard batch and layer-specific update size

Registered 2026-09-20 before E37a results. Follow-up to completed E35/E36.
Hypothesis: on E34 best states, increasing guard batch and/or limiting output-layer changes may reduce harmful accepted updates.

Use all 192 E35/E36 best-state units (3 seeds × 16 layers × 4 repeats). Keep their proposals exactly fixed: B128, radius .05, 16 directions; k1 is first of the same selected eight coordinates. Policies: all-k8, output-k1 (layer15 k1 and other layers k8), all-k1. Reuse previously measured independent diagnostic deltas; never feed these values into candidate selection or guard. This is an exploratory follow-up on a previously used diagnostic set, not independent confirmation or a training-selection gate.

Reconstruct the original train proposal/guard indices from the recorded deterministic seed. Preserve the original guard B128, and sample 896 additional unique train indices excluding the proposal and guard indices, using a separate seed. Nested guards B128/B512/B1024. Compute ordinary full-forward per-example losses, in chunks of 128 for all sizes, including baseline. Accept only strictly negative mean candidate-minus-baseline guard loss. Check B128 mean against saved E35 guard loss within 1e-6; record acceptance disagreement from floating rounding if any. No gradients, weight updates, test evaluation, or checkpoint selection.

Report separately per seed and layer group: guarded diagnostic delta (rejection=0), acceptance, fraction of accepted candidates with nonnegative diagnostic change, and harmful/beneficial accepted loss components. Positive loss delta means worse. Primary comparison: each policy/batch against original all-k8/B128 for each seed, both raw improvement and improvement per charged work. Four repeats do not become independent seeds.

Guard charged work=2*B*16 layer-examples per candidate (baseline and candidate); total selection work adds the original measured proposal work. Charge k1 the same proposal work as k8 because both reuse the same ranking. Batch-prefix diagnostic implementation measures combined k1/k8 work for reproducibility; this is not standalone candidate runtime. Report combined runtime separately and do not claim total FLOPs equivalence. A full all-layer policy's aggregate work is summed over its 64 units per seed. Subsequent learning requires further confirmation on intermediate states, not best-state diagnostic superiority alone.

Output: results/e37a-v60-20260920. Keep E35/E36 files unchanged. Source snapshots and hashes; unchanged model/ternary checks. Direction count, perturbation radius and proposal batch ablations remain unperformed E37b candidates.
