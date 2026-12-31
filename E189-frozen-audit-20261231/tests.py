import unittest
from audit import *
from report import passed
class AuditTests(unittest.TestCase):
    def test_splits(self):
        plan=read('plan.json')
        self.assertEqual(len(plan),120)
        for s in range(3):
            for k in [10,29,31,[40,107,110][s],3600]:
                layers=[]
                for j in range(8):
                    l,x=plan[f'{s}-{k}-{j}']
                    layers.append(l)
                    self.assertEqual(len(x),4864)
                    self.assertEqual(len(set(x)),4864)
                    self.assertTrue(np.isin(x,train).all())
                self.assertEqual(len(set(layers)),8)
                self.assertEqual([sum(a<=l<=b for l in layers) for a,b in [(0,0),(1,5),(6,9),(10,14),(15,15)]],[1,2,2,2,1])
    def test_strict(self):
        tie={q:dict(d=0,g=0,ce=0) for q in (8,3)}
        self.assertEqual(list(arms([tie]*3,[8,3]).values()),[[3,False]]*16)
        self.assertEqual(list(arms([{}]*3,[]).values()),[[None,False]]*16)
        v=dict(gain=.01,pp=.005,ce=-1e-9,deltaCE=0,accept=.05,paired=[.02,.02,-.01])
        self.assertTrue(passed(v))
        for k,x in [('gain',.00999),('pp',0),('ce',0),('deltaCE',.0001),('accept',0),('paired',[.1,0,0]),('paired',[.1,.1,-.010001])]:
            self.assertFalse(passed({**v,k:x}))
    def test_decisions(self):
        rows=read('main.json')+read('old.json')
        self.assertEqual(len(rows),120)
        for r in rows:
            top=r['ranking'][:4]
            self.assertEqual(len(r['arms']),16)
            self.assertEqual({str(x[0]) for x in r['arms'].values() if x[0]!=None},set(r['D']))
            for a,(q,ok) in r['arms'].items():
                abc=r['ABC']
                sel=abc[int(a[1])]
                accept=abc[2 if a[3]=='1' else int(a[1])]
                def key(i):
                    v=sel[str(i)]
                    return (v['ce'],i) if a[0]=='1' else (v['cw']-v['wc'],-v['g'],i)
                self.assertEqual(sorted(top,key=key)[0],q)
                v=accept[str(q)]
                self.assertEqual(ok,v['ce']<0 if a[2]=='1' else v['wc']>v['cw'] or (v['wc']==v['cw'] and v['g']>0))
                d=r['D'][str(q)]
                self.assertEqual(d['wc']-d['cw'],d['d'])
            for _,v,u,t in r['edges']:
                self.assertIn(t,[-1,0,1])
            for q,w in enumerate(r['old']):
                self.assertNotEqual(w,r['edges'][q][3])
                self.assertTrue(r['mode'] or w==0)
    def test_order(self):
        x=torch.randn(256,90)
        net=state(0)
        w=net._mats[0]
        expected=torch.zeros(256,81)
        for u in range(90):expected+=x[:,u,None]*w[:,u]
        from ordered import linear
        self.assertTrue(torch.equal(linear(x,w),expected))
        d=net.digest()
        with self.assertRaises(ValueError):
            with temporary(net,[(0,0,0,int(net.codes[0][0,0]))]):pass
        self.assertEqual(d,net.digest())
if __name__=='__main__':unittest.main(verbosity=2)

