import urllib.request,urllib.parse,hashlib,json,concurrent.futures,re
tree={a['path']:a['sha'] for a in json.load(open('/tmp/tree'))['tree']}
paths=[p for p in open('/tmp/paths').read().splitlines() if not re.search(r'194|195|val_data|test_data',p)]
paths+=['E195-A/audit.py','E195-B1/model.py','E195-B2/diag.py']
def fetch(p):
 try:
    b=urllib.request.urlopen('https://raw.githubusercontent.com/mssfj/tdt/4dba709dae2ee8a815214813f827b75c8fb23769/'+urllib.parse.quote(p),timeout=20).read()
    if hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()!=tree[p]:return 'FAIL '+p
    return 'OK '+p+' '+tree[p]+' '+str([l[:150] for l in b.decode().splitlines() if re.search('similarity.?match|local.?head|aux(iliary)?.?(head|classif)|local.?classif|kernel.?align|hsic|補助分類|局所(予測|分類|ヘッド|頭)|類似度(照合|整合)|fixed.?head|random.?head|centered.?gram',l,re.I)][:4])
 except:return 'FAIL '+p
with concurrent.futures.ThreadPoolExecutor(12) as pool:
 for r in pool.map(fetch,paths):print(r,flush=True)
