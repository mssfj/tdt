from cpu import *
import unittest
class Tests(unittest.TestCase):
    def test_ties(self):
        z=torch.tensor([[1.,1.,0.],[1.,1.,0.]])
        m,t=margin(z,torch.tensor([0,1]))
        d,n=predict(m,t,np.array([1,0]),np.zeros((1,2)))
        self.assertEqual(n,2)
        self.assertTrue((d==0).all())
    def test_rank(self):
        self.assertEqual(pick(np.zeros(256),np.zeros(256)).tolist(),list(range(0,32,2)))
    def test_gate(self):
        x=np.ones((18,9),int)*1000
        x[:,0]=850
        self.assertTrue(all(gate(x).values()))
        x[0,0]+=1
        self.assertFalse(gate(x)['fair'])
if __name__=='__main__': unittest.main(verbosity=2)
