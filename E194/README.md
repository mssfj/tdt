# mssfj · E194 operations

Root records actual contract id and Unix billing start, independently monitors from rental until confirmed off/deleted, arranges external fallback stop before 13h even if setup fails. One RTX 5060 Ti (preferred 16GB) or 5060, 150 GB disk preferred, dev image nvcc ≥13 sm_120, driver ≥580.65.06, Python 3.12 with CUDA 13 PyTorch supporting torch.mm out_dtype and fp32_precision, NumPy 2.3.5, g++, curl, gzip, sha256sum. No secret files. Only authenticated installed instance Codex executes host commands. Do not print keys. No in-place science fixes or second rental.

Place archive in a clean /workspace. Substitute independently supplied archive SHA, real id and original start:
```bash
set -euo pipefail
cd /workspace
echo "$ARCHIVE_SHA  E194-source.tar.gz" | sha256sum -c -
tar -xzf E194-source.tar.gz
cd E194
sha256sum -c SHA256SUMS
codex --version
codex login status
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvcc --version
python3 -c 'import numpy,torch; print(numpy.__version__,torch.__version__,torch.version.cuda)'
bash inputs.sh
bash build.sh gpu
test "$INSTANCE" = "$CONTAINER_ID"
test -n "${CONTAINER_API_KEY:-}"
test ! -e /workspace/live194
nohup setsid python3 -I watchdog.py /workspace/live194 "$INSTANCE" "$START_UNIX" </dev/null >/workspace/watch194.log 2>&1 &
```

Check watch194.log for armed, watch/pulse freshness, worker.log, preflight/forecast.json and preflight/gate.json. No armed event or stale watch → parent must stop independently. Guard authenticates GET own instance, launches worker in separate session, stops worker on >180s stall, STOP file or 900s remaining. On worker exit drain up to 720s, immediate on OFFHOST_OK, PUT stopped by 300s remaining with retries. Shutdown is not deletion. Root checks actual state and billing. Pre-arm failures require immediate external stop. Never restart interrupted runs automatically.

As each *.tar.gz.sha256 appears transfer it and corresponding tar.gz via authenticated download to private Library, verify sha256sum -c on receiving end. Include preflight, pilot P, every main and selected branch, audit and terminal. Do not read scientific results during training. Copy watchdog/worker logs separately, check for secrets. Only after all verified may host Codex touch /workspace/live194/OFFHOST_OK. If stopped with incomplete transfer preserve disk. Delete only after verified durable copies. Never add raw binaries to git.

CPU (fresh source directory, Python 3.12 torch 2.16 CPU NumPy 2.3.5):
```bash
sha256sum -c SHA256SUMS
bash inputs.sh
bash build.sh cpu
python3 run.py smoke ../smoke194
# folder ../received contains tar.gz + sidecars only, on same filesystem
python3 restore.py ../received ../verified194
python3 replay.py ../verified194
```
Smoke intentionally exercises blocked entry and mock stop. No real API. Read PREREG.md for scope. Rebuild tar from clean Git checkout (exclude generated and sidecar) using command in package.sh.
