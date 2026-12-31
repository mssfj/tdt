set -eu
s=${1:-/workspace/shared/e188-final-69089235/verified}/E188-corrected-69089235
mkdir -p src
cp "$s"/{network,quantizer,core,ordered}.py src/
sed '/^from torchvision/d;/^from residual_followup_models/d' "$s/matched.py" >src/matched.py
sed -n '/extern "C" void cpu/,$p' "$s/ordered.cu" >src/cpu.cpp
sed -i '/^lib.gpu/d' src/ordered.py
g++ -O3 -march=native -ffp-contract=off -shared -fPIC src/cpu.cpp -o src/kernels.so

