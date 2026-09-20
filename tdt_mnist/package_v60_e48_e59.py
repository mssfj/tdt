"""Archive completed E48-E59 records without changing historical sources."""
from pathlib import Path
import hashlib,json,zipfile
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
names=[f'e{i}-v60-20260920' for i in range(48,60)]+['e53r2-v60-20260920']
files=[];checkpoints=[]
for n in names:
 r=HERE/'results'/n;assert r.is_dir(),r
 files.extend(p for p in r.rglob('*') if p.is_file() and '__pycache__' not in str(p))
for p in files:
 if p.suffix=='.pt':
  c=torch.load(p,map_location='cpu',weights_only=False)
  assert isinstance(c,dict) and 'codes' in c and 'scales' in c,p
  w,s=c['codes'],c['scales']
  assert w.dtype==torch.int8 and w.numel()==99954 and bool((w.abs()<=1).all()),p
  assert s.numel()==16 and bool(torch.isfinite(s).all()) and bool((s>0).all()),p
  checkpoints.append(str(p.relative_to(ROOT)))
for p in (ROOT/'doc').glob('TDT-v6.0_E*.md'):
 if any(p.name.startswith(f'TDT-v6.0_E{i}_') for i in range(48,60)):files.append(p)
files.extend([HERE/'direct_edge_adoption_reference.json',Path(__file__)])
files=sorted(set(files));manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
zpath=ROOT/'doc/TDT-v6.0_E48-E59_実験データ.zip';assert not zpath.exists()
readme='''E48-E59の保存済み結果、checkpoint、当時のsources、失敗記録、報告を収録。
E48の最終確認は97.20%でv5.9直接辺seed0=97.24%に届かず不採択。その後の短時間探索も未採択。
E53初版とE53R2を両方保存。失敗/非採択を成功へ変更していない。
E57-E59の共通親E46など、先行成果はTDT-v6.0_E42-E47_実験データ.zipを併用する。単体で全先行実験を再現できるとの主張はしない。
全PTのcodes=int8三値99954、scale=有限正値16を検証した。数値監査/精度評価の記録は各結果rootにある。
SHA256SUMS.jsonは収録原ファイルのハッシュ。ZIPのCRCと全収録ハッシュを作成後検証した。
'''
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
 for p in files:z.write(p,p.relative_to(ROOT))
 z.writestr('README.txt',readme)
 z.writestr('CHECKPOINT_AUDIT.json',json.dumps(dict(passed=True,checkpoints=checkpoints),indent=2))
 z.writestr('SHA256SUMS.json',json.dumps(manifest,indent=2))
with zipfile.ZipFile(zpath) as z:
 assert z.testzip() is None
 assert len(z.namelist())==len(set(z.namelist()))
 assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
zpath.with_suffix('.zip.sha256').write_text(hashlib.sha256(zpath.read_bytes()).hexdigest()+'  '+zpath.name+'\n')
print(json.dumps(dict(files=len(files),checkpoints=len(checkpoints),bytes=zpath.stat().st_size,verified=True)))
