set -euo pipefail
mkdir -p raw
for f in train-images-idx3-ubyte train-labels-idx1-ubyte; do
    if ! test -s raw/$f; then
        curl -fsSL https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz | gzip -dc >raw/$f
    fi
done
sha256sum -c <<'SUM'
ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db  raw/train-images-idx3-ubyte
65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5  raw/train-labels-idx1-ubyte
SUM

