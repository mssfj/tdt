set -euo pipefail
s=${SOURCE:-../E188-corrected-69089235}
mkdir -p src
(cd "$s" && sha256sum -c "$OLDPWD/E188.sha256")
cp "$s"/{core,network,ordered,quantizer,fixtures}.py src/
sed '/^from torchvision/d;/^from residual_followup_models/d' "$s/matched.py" >src/matched.py
case "${1:-cpu}" in
cpu)
 sed -n '/extern "C" void cpu/,$p' "$s/ordered.cu" >src/cpu.cpp
 sed -i '/^lib.gpu/d' src/ordered.py
 g++ -O3 -march=native -ffp-contract=off -shared -fPIC src/cpu.cpp -o src/kernels.so;;
gpu)
 cp "$s/ordered.cu" src/
 cp "$s/build.sh" src/
 (cd src && bash build.sh) ;;
*) exit 2;;
esac
