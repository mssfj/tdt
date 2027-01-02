set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
case "$1" in
fixture|dev) ulimit -t 200; python -u run.py "$1";;
confirm) ulimit -t 3000; python -u run.py confirm;;
verify) ulimit -t 3000; python -u verify.py;;
summary) ulimit -t 200; python -u summary.py;;
*) exit 1;;
esac
