"""Archive E39 complete pilot evidence and checkpoints."""
import hashlib,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=HERE/'results/e39-v60-20260920'
def main():
    assert json.loads((ROOT/'FINISHED.json').read_text())['status']=='complete'
    assert len(list((ROOT/'trajectories').glob('*/*.pt')))==27
    paths=list(ROOT.rglob('*'))+[HERE/'experiment_v60_e39.py',HERE/'report_v60_e39.py',HERE/'E39_SWITCH_LEARNING_PROTOCOL.md',Path(__file__),BASE/'doc/TDT-v6.0_E39_切替学習比較.md',BASE/'doc/tdt-v6.3.txt']
    paths=sorted(set(p for p in paths if p.is_file()))
    target=BASE/'doc/TDT-v6.0_E39_実験データ.zip'
    if target.exists():raise RuntimeError('Archive already exists')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,str(p.relative_to(BASE)))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))==len(paths)
        assert sum(n.endswith('.pt') for n in z.namelist())==27
        for p in paths:assert z.read(str(p.relative_to(BASE)))==p.read_bytes()
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.zip.sha256').write_text(f'{digest}  {target.name}\n')
    print(json.dumps(dict(archive=str(target),files=len(paths),checkpoints=27,sha256=digest,bytes=target.stat().st_size)))
if __name__=='__main__':main()
