set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=b1
case "$1" in
blind|audit) ulimit -t 1500; python diag.py "$1";;
check) ulimit -t 3000; python check.py;;
report) ulimit -t 500; python report.py;;
*) exit 1;;
esac
