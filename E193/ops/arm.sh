set -euo pipefail
set +x
umask 077
: "${EXPECTED_ID:?}" "${OUT:?}" "${CONTAINER_API_KEY:?}" "${CONTAINER_ID:?}"
test "$CONTAINER_ID" = "$EXPECTED_ID"
test ! -e "$OUT/watchdog.log"
test ! -e "$OUT/started"
nohup setsid python3 -I -u "$PWD/ops/watchdog.py" "$OUT" "$EXPECTED_ID" >"$OUT/watchdog.log" 2>&1 </dev/null &
unset CONTAINER_API_KEY
sleep 25
python3 - "$OUT" <<'PY'
import sys,json
from pathlib import Path
from guard import Guard
g=Guard(Path(sys.argv[1]))
lines=(g.out/'watchdog.log').read_text().splitlines()
assert sum(json.loads(x)['event']=='heartbeat' for x in lines)>=2
print(lines[0])
print('Host GET, session and heartbeats verified. Root must cross-check ID and UTC.')
PY
