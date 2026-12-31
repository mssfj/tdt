# External Linux receiver only, using an already configured host alias and known host key.
set -euo pipefail
umask 077
: "${INSTANCE:?}" "${HOST_ALIAS:?}" "${DEST:?}"
[[ "$INSTANCE" =~ ^[0-9]+$ && "$HOST_ALIAS" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]
mkdir -p "$DEST"
cd "$DEST"
for ((n=0;n<90;n++)); do
    timeout 240 rsync -rt --ignore-existing --include='/*.tar.gz' --include='/*.tar.gz.sha256' --exclude='*' -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=yes' "$HOST_ALIAS:/workspace/e193-$INSTANCE-backup/" .
    for receipt in *.tar.gz.sha256; do
        test -f "$receipt" || continue
        [[ "$receipt" =~ ^[a-z0-9A-Z-]+\.tar\.gz\.sha256$ ]]
        read -r hash name < "$receipt"
        test "$name.sha256" = "$receipt"
        test -f "$name" || continue
        test "$(sha256sum "$name" | cut -d' ' -f1)" = "$hash"
    done
    test ! -e terminal.tar.gz.sha256 || { test -e terminal.tar.gz && exit 0; }
    sleep 10
done
