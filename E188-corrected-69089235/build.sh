set -eu
nvcc -arch=sm_120 -O3 --shared --fmad=false -Xcompiler=-fPIC,-ffp-contract=off,-march=native ordered.cu -o kernels.so
