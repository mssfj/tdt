"""CPU only. Run from this directory with python test_e169.py."""
import os, sys, unittest, tempfile, time, subprocess
from pathlib import Path
from unittest.mock import patch
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import HERE, PLAN, key, save, read, sources
sys.path.insert(0,str(HERE.parent/'tdt_mnist'))
import numpy as np
import torch
from selection import generated,designs,bootstrap,rank,pool,losses
from run import supervise
from report import report,choose,verify,rows_for
from worker import parent,unit,compare
from v7 import cli

class TestE169(unittest.TestCase):
    def test_pool(self):
        for n in (0,3,8,128,500):
            c = np.ones((8,81),np.int8)
            c.flat[:n] = 0
            edges,vs = pool(c,1,42)
            self.assertEqual(len(set(edges)),min(256,n*2))
            self.assertTrue(all(c[e.v,e.u]==0 and e.sign==(-1,1)[i%2] for i,e in enumerate(edges)))

    def test_fill(self):
        for n in (18,90,256):
            ids = list(range(n))
            arms = generated(ids,np.ones(n),12,True)
            self.assertEqual(arms['active'],ids[:128])
            for k in ('active','random'):
                self.assertEqual(arms[k][:64],ids[:64])
                self.assertEqual(len(set(arms[k])),min(n,128))

    def test_sampling(self):
        z = np.zeros((256,10))
        z[:,0] = np.arange(256)
        y = np.zeros(256,int)
        y[-3:] = 1
        s = designs(z,y,73)
        self.assertEqual(s['boundary'][0].tolist(),list(range(64)))
        for ix,w,b in s.values():
            self.assertEqual(len(ix),len(set(ix)))
            np.testing.assert_allclose(bootstrap(w,b,10).sum(1),1)
        ix,w,_ = s['stratified']
        self.assertAlmostEqual(w[ix>=253].sum(),3/256)

    def test_diversity(self):
        x = np.array([[1,0],[1,0],[0,1],[-1,0]])
        choices = {m:rank(x,list(range(4)),np.ones(2)/2,[np.arange(2)],m,555)
                   for m in ('mean','cover','J')}
        self.assertEqual(choices['mean'][:2],[0,1])
        self.assertEqual(choices['cover'][:2],[0,2])
        self.assertEqual(set(choices['J'][:2]),{0,2})
        d = losses([8,6,4,2],[1,2,3],[2,3])
        self.assertEqual((d['generation'],d['selection'],d['miss']),(2,2,4))

    def test_fallback(self):
        z = torch.tensor([[1.,0.]])
        ref = (z,z[None])
        bad = (z,z.flip(1)[None])
        self.assertEqual(compare(bad,ref,torch.tensor([0]))['d_mismatch'],1)
        f = dict(choices={'all/P/J':[0]},subsets={'all':[0]})
        t = dict(shared=1,generation=1,design=1,slice_P=1,fast_P=1,ordinary_P=5,audit_A=1)
        t['all/P/J'] = 1
        done = dict(times=t,elapsed=20,proposal_peak=0,audit_peak=0)
        self.assertEqual([next(rows_for(PLAN[0],f,done,[1],fast))['seconds']
                          for fast in (True,False)],[6,10])

    def test_cutoff(self):
        base = dict(layer=1,eligible=True,method='m',miss=1)
        rows = [dict(base,seconds=t) for t in (1,3,2)]+[dict(base,eligible=False,method='S')]
        self.assertAlmostEqual(choose(rows)['1']['deadline_seconds'],3.6)

    def test_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            cmd = [sys.executable,'-c','import time;time.sleep(15)']
            self.assertEqual(supervise(p,cmd,1,{},reserve=.2),124)
            book = read(p/'budget.json')
            self.assertGreater(book['attempts'][0]['charged'],.5)
            self.assertEqual(supervise(p,cmd,1,{},reserve=.6),124)
            self.assertEqual(len(read(p/'budget.json')['attempts']),1)

    def test_atomic_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            item = PLAN[0]
            net,ev = parent('initial',0,'cpu')
            x = torch.randn(1280,90,generator=torch.Generator().manual_seed(5))
            y = torch.arange(1280)%10
            digest = net.digest()
            def fake_s(engine,x,y):
                return None,torch.zeros_like(engine.q),None
            class Fixture:
                def __init__(self,net,l,b,e):
                    self.q=net.codes[l]
                measure = fake_s
            # A small real zero-edge pool on CPU. Stub only GPU sensitivity.
            with patch('worker.proposals.LegacySensitivity',Fixture),patch('worker.pool',side_effect=lambda *args: (pool(*args)[0][:18],pool(*args)[1])):
                with patch('worker.np.save',side_effect=OSError('interrupted audit')):
                    with self.assertRaises(OSError):
                        unit(p,item,net,ev,(x,y),torch.arange(1280))
                self.assertFalse((p/key(item)).exists())
                unit(p,item,net,ev,(x,y),torch.arange(1280))
            self.assertEqual(net.digest(),digest)
            save(p/'budget.json',dict(source=sources(),attempts=[]))
            report(p)
            self.assertEqual(read(p/'report.json')['completed'],1)
            self.assertEqual(read(p/'report.json')['verdict'],'UNDETERMINED')
            save(p/key(item)/'oracle.json',{})
            with self.assertRaises(ValueError):
                verify(p,item)

    def test_confirm_blocked(self):
        r = subprocess.run([sys.executable,'run.py','confirm'],cwd=HERE,capture_output=True)
        self.assertEqual(r.returncode,2)
        self.assertIn(b'UNDETERMINED',r.stdout)

if __name__=='__main__':
    cli.configure()
    unittest.main(verbosity=2)
