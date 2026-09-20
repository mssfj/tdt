"""Archive complete E38 evidence, including every acquired checkpoint."""
import hashlib,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=HERE/'results/e38-v60-20260920'
def main():
    assert json.loads((ROOT/'FINISHED.json').read_text())['status']=='complete'
    assert len(list((ROOT/'states').glob('*/*.pt')))==9
    paths=list(ROOT.rglob('*'))+[HERE/'experiment_v60_e38.py',HERE/'report_v60_e38.py',HERE/'E38_INITIAL_INTERMEDIATE_PROTOCOL.md',Path(__file__),BASE/'doc/TDT-v6.0_E38_初期途中確認.md',BASE/'doc/tdt-v6.2.txt']
    paths=sorted(set(p for p in paths if p.is_file()))
    target=BASE/'doc/TDT-v6.0_E38_実験データ.zip'
    if target.exists():raise RuntimeError('Archive exists; inspect rather than overwrite')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,str(p.relative_to(BASE)))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))==len(paths)
        assert sum(n.endswith('.pt') for n in z.namelist())==9
        for p in paths:assert z.read(str(p.relative_to(BASE)))==p.read_bytes()
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.zip.sha256').write_text(f'{digest}  {target.name}\n')
    print(json.dumps(dict(archive=str(target),files=len(paths),checkpoints=9,sha256=digest,bytes=target.stat().st_size)))
if __name__=='__main__':main()
