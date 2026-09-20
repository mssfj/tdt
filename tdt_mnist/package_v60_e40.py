"""Package all E40 evidence and 36 checkpoints."""
import hashlib,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=HERE/'results/e40-v60-20260920'
def main():
    assert json.loads((ROOT/'FINISHED.json').read_text())['runs']==6
    assert len(list((ROOT/'trajectories').glob('*/*.pt')))==36
    paths=sorted(set(p for p in list(ROOT.rglob('*'))+[HERE/'experiment_v60_e40.py',HERE/'report_v60_e40.py',HERE/'E40_ADAPTIVE_CARDINALITY_PROTOCOL.md',Path(__file__),BASE/'doc/TDT-v6.0_E40_適応更新数比較.md',BASE/'doc/tdt-v6.4.txt'] if p.is_file()))
    target=BASE/'doc/TDT-v6.0_E40_実験データ.zip'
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
