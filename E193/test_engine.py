import unittest,tempfile,sys
from engine import *
class CoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=tempfile.TemporaryDirectory()
        cls.ids,cls.hold=plan(Path(cls.out.name))
        cls.data=dataset(cls.ids,'cpu')
    def test_schedule(self):
        self.assertEqual((SWITCH,N),(21120,704))
        self.assertEqual(len(set(SEEDS+[CAL])),7)
        self.assertTrue(set(SEEDS).isdisjoint([0,1,2]))
        self.assertFalse(np.intersect1d(self.ids,self.hold).size)
        self.assertTrue((self.data[1][self.hold]==-1).all())
        for s in SEEDS+[CAL]:
            stream=Stream(self.ids,s)
            for i in [0,16,SWITCH-16,SWITCH,120*N]:
                self.assertEqual(sorted(stream.layer(t) for t in range(i,i+16)),list(range(16)))
                a,b=samples(stream,i)
                self.assertEqual(len(set(a)|set(b)),512)
                self.assertFalse(np.intersect1d(self.hold,np.r_[a,b]).size)
    def test_fixture(self):
        fixtures.basics()
        x,y=get(self.data,self.ids[:256])
        self.assertEqual(len(fixtures.all6(x,'cpu',Path(self.out.name),CAL)),96)
    def test_r0(self):
        a,b=[PathState(CAL,self.ids,'cpu') for _ in range(2)]
        for _ in range(32):
            r=a.step(self.data,'R0',False)
            x,d=oracle(b,self.data)
            compare(r,x,d,a,b)
        self.assertEqual(a.i,32)
    def test_resume(self):
        a=PathState(CAL,self.ids,'cpu')
        a.meta['i']=SWITCH-16
        for _ in range(16):
            self.assertEqual(a.step(self.data,'S',True)['policy'],'R0')
        snap=a.snapshot()
        save(Path(self.out.name)/'switch.pt',snap)
        b=PathState(CAL,self.ids,'cpu',torch.load(Path(self.out.name)/'switch.pt',map_location='cpu',weights_only=True))
        self.assertEqual(a.cost,b.cost)
        self.assertEqual(a.meta,b.meta)
        for _ in range(16):
            x=a.step(self.data,'S',True);y=b.step(self.data,'RB',True)
            self.assertEqual(x['policy'],'RB')
            for k in x:
                if k!='cost':self.assertEqual(x[k],y[k])
            self.assertEqual(a.net.digest(),b.net.digest())
            self.assertEqual(a.meta,b.meta)
    def test_unlock_and_tie(self):
        for z,bits,i,expected in [(127,[],0,True),(128,[1]*60+[0]*140,0,False),
            (128,[1]*61+[0]*139,0,True),(1000,[],SWITCH,True)]:
            a=dict(i=i,last=[bits]*16,edit=[False]*16)
            self.assertEqual(mode(a,2,z),expected)
        for p in POLICIES[:3]:
            self.assertEqual(winner(p,[8,3],{q:dict(dg=[0,0],ce=1.) for q in [8,3]}),3)
            self.assertIsNone(winner(p,[],{}))
if __name__=='__main__':unittest.main(verbosity=2)

