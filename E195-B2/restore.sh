set -eu
echo 'ab026de6665469359790fa2441be83b61112abd673e60657d0f9915d94b462ca  ../E195-B1/E195-B1-raw.tar.gz' | sha256sum -c -
mkdir b1
tar xf ../E195-B1/E195-B1-raw.tar.gz -C b1
cd b1
sha256sum -c manifest.sha256 > checked
test "$(grep -c ': OK$' checked)" = 216
sha256sum manifest.sha256 model.py lock.json PREREG.md
