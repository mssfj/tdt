import unittest, gzip
from cpu import *

class GateTests(unittest.TestCase):
    def test_rules(self):
        d=dict(legacy=100,fair=86,random1=85,active1=85,uniform=86)
        self.assertEqual(gate(d,d)[::2],('random1',True))
        for k,v in [('legacy',0),('legacy',99),('fair',84),('uniform',85)]:
            self.assertFalse(gate({**d,k:v},d)[2])
        self.assertFalse(gate(d,dict(d,random1=101))[2])

    def test_shortage(self):
        f=read(R/U[0]/'frozen.json')
        f['receivers']=[0,1]
        for n in (16,19):
            f['edges']=[[1,int(i>0),i,s] for i in range(n) for s in (-1,1)]
            f['order']=list(range(2*n))
            f['choices']['S']=list(range(16))
            f['subsets']['random']=list(range(2*n))
            d=submit(f,0,list(range(2*n)))
            if n==16: self.assertIn('excluded',d)
            else:
                self.assertEqual(len(d['active1'][0]),16)
                self.assertIn(36,d['active1'][0])

    def test_replay(self):
        raw=gzip.decompress(Path('draws.json.gz').read_bytes()) if Path('draws.json.gz').exists() else Path('draws.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),read('freeze.json')['draws'])
        ds=json.loads(raw)
        recorded=read('loss.json')
        for i,u in enumerate(U):
            f=read(R/u/'frozen.json')
            self.assertEqual(ds[u],submit(f,i))
            a=read(R/u/'oracle.json')['A']
            for m,rows in ds[u].items():
                self.assertEqual(recorded[u][m],[max(a)-max(a[k] for k in row) for row in rows])
        for m,v in read('gate.json')['total_milli'].items():
            self.assertEqual(v,sum(sum(recorded[u][m])*(1000//len(recorded[u][m])) for u in U))

if __name__=='__main__': unittest.main(verbosity=2)
