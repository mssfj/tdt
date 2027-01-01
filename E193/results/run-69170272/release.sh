#!/usr/bin/env bash
# Run only in a GitHub-authenticated workspace authorized to publish the raw archive.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
: "${TARGET_COMMIT:?supply the full verified result commit SHA}"
[[ "$TARGET_COMMIT" =~ ^[0-9a-f]{40}$ ]]
repo=mssfj/tdt
tag=e193-69170272
python3 "$root/check_assets.py" outer
gh auth status --hostname github.com >/dev/null 2>&1
gh release create "$tag" --repo "$repo" --target "$TARGET_COMMIT" --draft --title 'E193 69170272 • raw backups' --notes "17 outer tar archives, containing 26 original archives and their SHA-256 sidecars. See E193/results/run-69170272/manifest.json at $TARGET_COMMIT."
gh release upload "$tag" --repo "$repo" outer/E193-69170272-*-backup.tar "$root/manifest.json"
tmp=$(mktemp -d)
gh release download "$tag" --repo "$repo" --dir "$tmp"
cmp "$tmp/manifest.json" "$root/manifest.json"
python3 "$root/check_assets.py" "$tmp"
gh release edit "$tag" --repo "$repo" --draft=false --latest=false
gh release view "$tag" --repo "$repo" --json url,isDraft,assets

