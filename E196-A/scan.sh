set -eu
curl -fsSL 'https://api.github.com/repos/mssfj/tdt/git/trees/4dba709dae2ee8a815214813f827b75c8fb23769?recursive=1' -o /tmp/tree
python - <<'PY'
import json,re
a=json.load(open('/tmp/tree'))
assert not a['truncated']
p=[f['path'] for f in a['tree'] if re.search(r'\.(py|md|cu|cpp|rs)$',f['path']) and not re.search(r'E19[45]|results/|archive/',f['path'],re.I)]
open('/tmp/paths','w').write('\n'.join(p))
PY
python scan.py > scan.log
base64 -d search.gz.b64 |gzip -dc |cmp - scan.log
