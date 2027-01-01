set -euo pipefail
cd "$(dirname "$0")"
find . -type f ! -path './src/*' ! -path './raw/*' ! -path '*__pycache__*' ! -name SHA256SUMS ! -name E194-source.tar.gz.sha256 -printf '%P\n' | LC_ALL=C sort | xargs sha256sum > SHA256SUMS
cd ..
tar --sort=name --mtime=@0 --owner=0 --group=0 --mode='u+rwX,go+rX,go-w,a-x,a+X' --exclude='E194/E194-source.tar.gz.sha256' --exclude=E194/ops --exclude=E194/src --exclude=E194/raw --exclude='__pycache__' -czf E194-source.tar.gz E194
sha256sum E194-source.tar.gz >E194/E194-source.tar.gz.sha256
cat E194/E194-source.tar.gz.sha256
stat -c %s E194-source.tar.gz
