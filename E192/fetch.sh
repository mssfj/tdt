set -euo pipefail
cd ref
for file in design.tar.gz trajectories-{0,1,2}-{0,1}.tar.gz; do
  test -s "$file" || curl --retry 2 -fsSL https://raw.githubusercontent.com/mssfj/tdt/1092b3a8afb3ab70ac1ac67f25c855d945ec5671/E191/"$file" -o "$file"
  grep "  $file$" SHA256SUMS | sha256sum -c -
  tar xzf "$file"
done
