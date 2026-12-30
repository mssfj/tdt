from run import *
import unittest

class Tests(unittest.TestCase):
    def test_gate(self):
        x=np.zeros((13,9),int)
        x[0,0]=85
        x[5,0]=86
        x[-1,0]=100
        self.assertTrue(all(gate(x).values()))
        x[5,0]=85
        self.assertFalse(gate(x)['uniform'])
        x[-1,0]=0
        self.assertFalse(gate(x)['fair15'])
        x[0,8]=1
        self.assertFalse(gate(x)['later'])

    def test_cycle(self):
        self.assertEqual(cycle([[1,4],[],[2],[3,5]]),[1,2,3,4,5])
        self.assertEqual(pairs([4,1,5]),{0:[1],2:[4,5]})

    def test_draws(self):
        for j,u in enumerate(UNITS):
            f=read(ROOT/u/'frozen.json')
            a,c=generate(f,j)
            self.assertTrue((a[:,0]//2==a[:,1]//2).all())
            self.assertTrue((a[:,4]//2==a[:,5]//2).all())
            self.assertEqual((a[0,0]!=a[0,1]).sum(),c['fixed_flippable'])
            self.assertTrue((a[:,0]==a[0,0]).all())

if __name__=='__main__': unittest.main(verbosity=2)
