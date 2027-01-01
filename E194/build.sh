set -euo pipefail
s=${SOURCE:-base}
mkdir -p src
(cd "$s" && sha256sum -c "$OLDPWD/E188.sha256")
cp "$s"/{core,network,ordered,quantizer,fixtures}.py src/
sed '/^from torchvision/d;/^from residual_followup_models/d' "$s/matched.py" >src/matched.py
echo >>src/matched.py
cat >>src/matched.py <<'PY'
class ExactIdentitySTE(torch.autograd.Function):
    """Exactly return the quantized forward value, exactly pass arbitrary dL/dx."""
    @staticmethod
    def forward(ctx, original, quantized):
        return quantized.clone()

    @staticmethod
    def backward(ctx, upstream):
        return upstream, None


PY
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
