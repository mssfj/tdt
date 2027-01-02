set -eu
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
case "$1" in
dev) ulimit -t 600; python -u run.py dev;;
fit) ulimit -t 3200; python -u run.py fit;;
audit) ulimit -t 500; python -u run.py audit;;
verify) ulimit -t 2200; python -u verify.py;;
report) ulimit -t 300; python -u report.py;;
*) exit 1;;
esac
