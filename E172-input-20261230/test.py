from cpu import *
import unittest

class Tests(unittest.TestCase):
    def test_rules(self):
        x=np.zeros((13,9),int)
        x[[0,9,11,12],0]=[3,3,4,8]
        self.assertTrue(all(gate(x).values()))
        for i,v,key in [(9,2,'benchmark'),(11,3,'uniform'),(12,3,'fair')]:
            y=x.copy()
            y[i,0]=v
            self.assertFalse(gate(y)[key])
        x[0,3]=1
        self.assertFalse(gate(x)['later'])

    def test_order(self):
        for j,u in enumerate(UNITS):
            f=read(ROOT/u/'frozen.json')
            feat=read('features.json')['units'][u]
            a=choose(f,feat,j)
            self.assertTrue((a[:,:4]//2==a[0,0]//2).all())
            pool=f['subsets']['random']
            for v in f['receivers']:
                ids=[i for i in pool if f['edges'][i][1]==v]
                def ma(i): return feat['ma'][f['edges'][i][2]]
                for k,sign in [(0,-1),(4,1)]:
                    selected=[int(i) for i in a[0,k] if f['edges'][i][1]==v]
                    self.assertEqual([ma(i) for i in selected],sorted({i//2:ma(i) for i in ids}.values(),reverse=sign<0)[:len(selected)])
                    for i in selected:
                        if i^1 in pool:
                            self.assertLess(f['order'].index(i),f['order'].index(i^1))

if __name__=='__main__': unittest.main(verbosity=2)
