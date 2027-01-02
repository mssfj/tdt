"""Isolated synthetic end-to-end test. No MNIST samples or evaluation IDs."""
import tempfile,os,runpy,sys
from pathlib import Path
import audit as a
root=Path.cwd()
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    for p in [*root.glob('19300*-S'),root/'hashes.json']:
        Path(p.name).symlink_to(p)
    # Synthetic universe for validating the disjoint split logic only.
    a.np.savetxt('safe.txt',a.np.arange(60000),fmt='%d')
    Path('safe.sha256').write_text(a.sha(Path('safe.txt').read_bytes()))
    h,dev,A,Q,C=a.split()
    def fixture(ids):
        assert not a.np.intersect1d(ids,C).size
        if mode=='A':assert a.np.array_equal(ids,A)
        if mode=='Q':assert a.np.array_equal(ids,Q)
        if mode=='blind':assert set(ids)<=set(dev)
        g=a.t.Generator().manual_seed(195+len(ids))
        return a.t.randn(9,90,generator=g),a.t.randint(10,(9,),generator=g)
    a.data=fixture
    for mode in ['blind','A','Q']:
        a.run(mode)
        if mode=='A':Path('A.sha256').write_text(a.sha(Path('A.json').read_bytes()))
    import contextlib,io
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(str(root/'check.py'))
    print('PASS synthetic only: disjoint split, blind/A/freeze/Q, 36 units, seed checks',a.time.process_time())
