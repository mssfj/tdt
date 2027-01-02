set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=src
ulimit -v 4194304
ulimit -t 6000
case "$1" in
restore)
ulimit -t 600
mkdir src
cat ../E196-A/raw.b64.a{a,b,c,d,e,f} |base64 -d >src/input.tgz
cd src
echo 'ffc673555dd2665614153437fef0788429bf0d52d114dbedce67a9fe620b6d0e  input.tgz'|sha256sum -c -
tar xzf input.tgz
sha256sum -c manifest.sha256 > checked
test "$(grep -c 'OK$' checked)" = 384
cmp frozen.json ../../E196-A/frozen.json
cmp core.py ../../E196-A/core.py
sha256sum manifest.sha256 frozen.json core.py all.csv
;;
pre) ulimit -t 600; python audit.py pre;;
score) python audit.py score;;
verify) python verify.py;;
*) exit 1;;
esac
