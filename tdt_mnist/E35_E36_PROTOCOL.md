# E35/E36: initial and recovered E34 best diagnostics

Registered 2026-09-20 before diagnostic execution. No training or official test access.
Purpose: distinguish inaccurate finite-change predictions from multi-coordinate interference.
Original 30/120/600 checkpoints are absent. Recover best.pt and summary.json from the v6.0 publication ZIP without overwriting existing files. Only initial and validation-loss-selected best states are studied; best is not labelled plateau.

Fixed design: seeds 0/1/2; initial and E34-output best; all 16 layers; four repeats. Each unit uses train B128 proposal, disjoint train B128 guard, and diagnostic B512. Diagnostic examples are shared across seeds/repeats (first 512), and have prior use; repeats are not independent seeds. No diagnostic feedback to proposals. E31 settings: radius .05, 16 Rademacher directions, legal adjacent changes, top eight predicted improvements. Compare the top single update with the identical proposal's full set, and sum of actual single-update loss deltas with actual set delta. Negative delta means improvement; positive (set minus sum) means harmful interference. Record every selected coordinate and predicted/actual deltas on proposal, guard and diagnostic batches; count zero proposals explicitly. Guard independently accepts k1/k8 on strict loss decrease. All actual deltas use ordinary full forward, not local injection.

Report by state and seed separately: sign accuracy among selected changes, mean prediction and actual proposal delta, k1/k8 raw and guarded diagnostic delta, guard false-improvement rate, and interference. No significance claim from repeats. No automatic training gate: this is baseline diagnosis, not evidence an improved method beats controls. E37 and subsequent learning depend on these findings.

Verify all-layer suffix reconstruction, legal ternary candidates, unchanged source models, and recovered best validation losses. Record hashes, software/GPU, elapsed time and full-forward/suffix layer-example counts. These counts are not FLOPs; scoring and diagnostic work are reported separately. Preserve old outputs. New output root: results/e35-e36-v60-20260920.
