set -euo pipefail
mkdir -p raw
for f in train-images-idx3-ubyte train-labels-idx1-ubyte; do
  if ! test -f raw/$f; then curl -fsSL "https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz" | gzip -dc >raw/$f; fi
done
base=https://github.com/mssfj/tdt/releases/download
test -f old132.tgz || curl -fsSL "$base/repository-data-20261007/document-9f729ef144a9c209.tar.gz" -o old132.tgz
test -f old133.tar || curl -fsSL "$base/experiment-archive-20261006/archive-000-bundle-000.tar" -o old133.tar
sha256sum -c <<'SUM'
1d3790744de2cdfd8f121c75ead50fc129aaf53c53b37590d1afa08205f13860  old132.tgz
636e15e1ef603652a5499810a88cf50edb0bf45e8c287f19aa4ab64906276e31  old133.tar
SUM
tar xOf old132.tgz >132.zip
tar xOf old133.tar >133.zip
sha256sum -c <<'SUM'
1d83a19a42c2acc072a16951dc93b3f5826e980fc02b6600792d69f8c1a12ff6  132.zip
d7dfc5b136b1b631e566bd8f574197ae4bb578828aa33cc21d8f9648e45521d9  133.zip
SUM

