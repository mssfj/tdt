set -euo pipefail
out=$(realpath "$1")
dest=$(realpath "$2")
mkdir "$dest"
cd "$out"
# Keep only experiment artifacts. Never include runtime credentials or shell transcripts.
find . -maxdepth 2 -type f \( -name '*.json' ! -name external.json -o -name '*.jsonl' -o -name '*.pt' -o -name '*.npz' \) -print0 | sort -z | tar cf - --null -T - | gzip -1 | split -b 32M -d -a 5 - "$dest/run.tar.gz."
(cd "$dest"; sha256sum run.tar.gz.* >SHA256SUMS; sha256sum -c SHA256SUMS)
