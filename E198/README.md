**Final outcome after authorized private restoration: [historical replay STOP](resume/README.md).** The original missing-input report follows unchanged.

# E198 · mssfj · STOP at input gate

The CPU diagnostic exited normally at the missing-input gate. **0/24 scored. Historical inference unavailable.** This is neither evidence of a historical GPU acceptance error nor evidence against the guard hypothesis. No learning, GPU, new candidates, original downloads, D2/Q/Vsel or official validation/test evaluations. No E199.

[Pre-score freeze](https://github.com/mssfj/tdt/commit/824f13aaeef00e26238ce3f399d6bf0bef9a197e) includes the protocol, expected file hashes, implementation and exact adjudication IDs. The previously restored E194 directory was absent on reattachment. None of the 46 expected local inputs were available, including the six F checkpoints underlying 24 units, fixed audit log and two training IDX files. Published hashes alone cannot supply weights or logged choices. No replacements permitted. See status.json. The earlier E194 verification is unaffected.

NumPy 2.3.5. The reconstructed 37,712 training ID sequence matches the E194 digest. The P/B/G union has 14,619 unique IDs. The frozen 512 are disjoint from that union. verify.py independently checks all indices using direct population draws and the STOP record. No actual logged batch hashes, candidate directions, B/G losses, q, decisions or ordered fixtures could be checked. Both time strata and all seeds have unavailable effects, disagreement and acceptance rates. B, G and adjudication calls each zero. No imputation. Only the synthetic decision-boundary fixture passed, prior to input checks. Downstream scoring code remains untested on historical inputs.

CPU seconds / peak KiB measured per process: freeze 0.1614 / 27848, run 0.1747 / 27856, independent verification 0.1874 / 29348. Total measured 0.524 CPU s, maximum 28.7 MiB. Initial limit setup failed before the freeze when attempting to raise an 8 s shell limit. Fixed by retaining 8 s for freeze. A preliminary NumPy train-hash check was capped at 3 CPU s. Allowing 8 s for the aborted setup and 3 s for the preliminary check keeps the conservative numerical work bound below 12 CPU s. Platform connection and GitHub metadata transfers excluded. No original transfer.

To reproduce this missing-input record in a fresh empty scratch directory, copy only audit.py, plan.json, expected.json, PREREG.md, FROZEN.sha256 and verify.py under E198/. Leave the archived status unchanged. Run from the scratch root with Python 3.12 and NumPy 2.3.5.

```bash
set -e
(cd E198 && sha256sum -c FROZEN.sha256)
ulimit -v 4194304
python3 E198/audit.py run
(ulimit -t 8; python3 E198/verify.py)
```

