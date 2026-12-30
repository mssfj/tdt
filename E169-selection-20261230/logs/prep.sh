set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH=/venv/main/bin:$PATH
record(){
 local name=$1 rc=0
 shift
 date -u +"%FT%TZ start $name" >> logs/status
 printf '%q ' "$@" >> logs/commands
 echo >> logs/commands
 "$@" > "logs/$name.log" 2>&1 || rc=$?
 date -u +"%FT%TZ end $name exit=$rc" >> logs/status
 tail -c 650 "logs/$name.log"
 return "$rc"
}
if [[ $0 == logs/prep.sh ]]; then
record hardware bash -ec 'pwd; git rev-parse HEAD; nvidia-smi; df -B1 /workspace; which python; python -c "import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.version.cuda,torch.cuda.is_available())"'
export CUDA_VISIBLE_DEVICES=''
record restore python restore.py
record verify python restore.py
record tests python test_e169.py
record smoke python run.py smoke
if [[ ! -f ../tdt_mnist/data/MNIST/raw/train-images-idx3-ubyte ]]; then
record mnist python -c "from torchvision.datasets import MNIST; MNIST('../tdt_mnist/data',train=True,download=True)"
fi
record inputs sha256sum parents/*.pt ../tdt_mnist/data/MNIST/raw/train*ubyte
fi
