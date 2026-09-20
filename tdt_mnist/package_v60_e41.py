"""Package all E41 confirmation evidence and 36 checkpoints."""
import hashlib,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=HERE/'results/e41-v60-20260920'
def main():
    assert json.loads((ROOT/'FINISHED.json').read_text())['runs']==6
    assert len(list((ROOT/'trajectories').glob('*/*.pt')))==36
    paths=sorted(set(p for p in list(ROOT.rglob('*'))+[HERE/'experiment_v60_e41.py',HERE/'report_v60_e41.py',HERE/'E41_CONFIRMATION_PROTOCOL.md',Path(__file__),BASE/'doc/TDT-v6.0_E41_追加seed確認.md',BASE/'doc/tdt-v6.5.txt'] if p.is_file()))
    target=BASE/'doc/TDT-v6.0_E41_実験データ.zip'
    if target.exists():raise RuntimeError('Archive exists')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,str(p.relative_to(BASE)))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==len(paths)
        assert sum(n.endswith('.pt') for n in z.namelist())==36
        for p in paths:assert z.read(str(p.relative_to(BASE)))==p.read_bytes()
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.zip.sha256').write_text(f'{digest}  {target.name}\n')
    print(json.dumps(dict(archive=str(target),files=len(paths),checkpoints=36,sha256=digest,bytes=target.stat().st_size)))
if __name__=='__main__':main()
