"""Archive completed discovery runs and preserve numerical failures."""
from pathlib import Path
import hashlib,json,zipfile
import torch
BASE=Path(__file__).resolve().parent.parent
EXPS=['e42','e43','e43r2','e44','e44b','e45','e45b','e46','e47','e47r2']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    files=[]
    for exp in EXPS:files.extend(p for p in (BASE/'tdt_mnist/results'/f'{exp}-v60-20260920').rglob('*') if p.is_file())
    for n in range(42,48):
        files.extend(BASE.glob(f'doc/TDT-v6.0_E{n}_*.md'))
        files.extend(BASE.glob(f'tdt_mnist/E{n}*.md'));files.extend(BASE.glob(f'tdt_mnist/E{n}*.json'))
    files.extend([BASE/'doc/tdt-v6.6.txt',BASE/'tdt_mnist/ADOPTION_DIRECT_EDGE_AMENDMENT.md',BASE/'tdt_mnist/SEARCH_BUDGET_AMENDMENT.md',BASE/'tdt_mnist/direct_edge_adoption_reference.json',Path(__file__)])
    files=sorted(set(files));checks=0
    for p in files:
        if p.suffix=='.pt':
            ck=torch.load(p,map_location='cpu',weights_only=False);c,s=ck['codes'],ck['scales'];assert c.numel()==99954 and c.dtype==torch.int8 and bool((c.abs()<=1).all()) and s.numel()==16 and bool((s>0).all());checks+=1
    manifest=dict(experiments=EXPS,checkpoint_count=checks,test_evaluations=0,files=[dict(path=str(p.relative_to(BASE)),bytes=p.stat().st_size,sha256=digest(p)) for p in files])
    out=BASE/'doc/TDT-v6.0_E42-E47_実験データ.zip';assert not out.exists()
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,str(p.relative_to(BASE)))
        z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
        for r in manifest['files']:assert hashlib.sha256(z.read(r['path'])).hexdigest()==r['sha256']
    out.with_suffix('.zip.sha256').write_text(digest(out)+'  '+out.name+'\n')
    print(json.dumps(dict(zip=str(out),checkpoints=checks,files=len(files),bytes=out.stat().st_size,sha256=digest(out)),ensure_ascii=False))
if __name__=='__main__':main()
