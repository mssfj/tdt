# CPU verification · mssfj

Start with an empty directory. Place the original E194-source.tar.gz and the 12 private outer tar files in outer/. Copy the contents of this results directory into pub/. Names and SHA256 are recorded in outer.sha256, inner.sha256 and payload.sha256. containers.csv maps each outer file to its members. Keep the raw archives private. Verify the manifests against this Git commit before extracting. Use Python 3.12 with CPU PyTorch 2.16.0, NumPy 2.3.5, g++, GNU tar, curl and gzip. Preserve tar mtimes and use one filesystem for hard links.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c pub/outer.sha256
mkdir inner
for f in outer/*.tar; do tar -xf "$f" -C inner; done
sha256sum -c pub/inner.sha256
(cd inner; sha256sum -c *.sha256)
tar -xzf outer/E194-source.tar.gz
(cd E194; sha256sum -c SHA256SUMS; bash build.sh cpu; bash inputs.sh)
python3 E194/restore.py inner verified
cmp E194/SHA256SUMS verified/preflight/SHA256SUMS
sha256sum -c pub/payload.sha256
mkdir regenerated
cp pub/{inner,outer}.sha256 regenerated/
# manifest.py writes pub/containers.csv and pub/payload.sha256 in this scratch copy
cp pub/{payload.sha256,containers.csv} regenerated/
python3 pub/manifest.py
cmp pub/payload.sha256 regenerated/payload.sha256
cmp pub/containers.csv regenerated/containers.csv
(cd E194; python3 replay.py ../verified; python3 ../pub/check.py ../verified ../regenerated)
for f in audit.csv decision.json curves.csv endpoints.csv gate.json timing.csv weights.csv; do cmp "pub/$f" "regenerated/$f"; done
```

inputs.sh fetches only the two training IDX files. No official test download or validation scoring. Use the pinned source even if dev advances. CPU endpoint comparisons are to archived predictions aggregated as metrics. The CSVs retain the original device metrics after the tolerance test. All CE signs in decision.json follow the preregistration. Blank first_CE05 indicates no observed crossing or an inapplicable short branch. GPU timestamps describe saved completion order, not external billing.

