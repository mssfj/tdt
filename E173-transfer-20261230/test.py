from study import *
import unittest
class Tests(unittest.TestCase):
    def test_split(self):
        p,a,prev=split()
        self.assertEqual(len(set(p.flatten())|set(a.flatten())),19968)
        self.assertEqual(len(prev),49)
    def test_sensitivity(self):
        from unittest.mock import patch
        import forward_coordinate_engine_v2 as eng
        from types import SimpleNamespace
        x=torch.randn(16,90,generator=torch.Generator().manual_seed(7))
        y=torch.arange(16)%10
        net,ev,_=parent(1,'middle',7)
        args=SimpleNamespace(layer=7,batch=16,codes=torch.cat([z.flatten() for z in net.codes]),
             scales=net.scales,x=x,y=y,activation='relu',mode='basis',basis=torch.eye(81)[:,None,:],radius=.01)
        def mm(a,b,out_dtype): return a.float()@b.float()
        with patch.object(torch,'mm',mm):
            _,g=eng.VectorEngine.run(args)
        t=ev['t']+1
        m=ev['first']*.9+.1*g
        v=ev['second']*.99+.01*g*g
        ref=m/(1-.9**t)/((v/(1-.99**t)).sqrt()+1e-8)
        q=sensitivity(net,net.forward(x,trace=True),7,y,ev)
        np.testing.assert_allclose(q.flatten(),ref.numpy(),atol=1e-6,rtol=1e-5)
    def test_forward(self):
        net,ev,meta=parent(2,'late',13)
        edges,vs=pool(net.codes[13].numpy(),13,123)
        x=torch.randn(1024,90,generator=torch.Generator().manual_seed(123))
        y=torch.arange(1024)%10
        d,ce=measure(net,[e.tuple() for e in edges[:4]],x,y)
        self.assertEqual(d.shape,(4,1024))
        self.assertEqual(net.digest(),meta['digest'])
        self.assertTrue(np.isin(d,[-1,0,1]).all())
if __name__=='__main__': unittest.main(verbosity=2)
