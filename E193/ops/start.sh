set -euo pipefail
set +x
unset CONTAINER_API_KEY
umask 077
: "${OUT:?}"
test ! -e "$OUT/started"
mkdir "$OUT/worker.lock"
trap 'touch "$OUT/worker.done"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -c 'from guard import Guard;import os,pathlib;Guard(pathlib.Path(os.environ["OUT"]))'
sha256sum -c SHA256SUMS
codex --version
codex login status >/dev/null 2>&1
nvidia-smi --query-gpu=name,driver_version --format=csv
nvcc --version
bash build.sh gpu
bash inputs.sh
python3 run.py gpu "$OUT"
python3 verify.py "$OUT"
bash pack.sh "$OUT" "$OUT-parts"
