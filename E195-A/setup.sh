set -eu
D=../E188-corrected-69089235
cp "$D"/{network,quantizer,ordered}.py .
sed -n '/extern "C" void cpu/,$p' "$D/ordered.cu" > kernel.cpp
sed -i '/lib.gpu/d' ordered.py
g++ -shared -fPIC -O3 -ffp-contract=off kernel.cpp -o kernels.so
