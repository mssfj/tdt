import unittest
from report import gate
from run175 import *
class Tests(unittest.TestCase):
    def test_split(self):
        P,A,old,h=split()
        self.assertEqual(len(set(P.flat)|set(A.flat)),5120)
        self.assertEqual(h['overlap'],0)
        print('free train',h['free_train'],'diagnostic P',h['P_diagnostic'])
    def test_tie(self):
        c=np.zeros((256,256),int)
        g=np.zeros(256)
        self.assertTrue(ties(c,g)['ID'])
        self.assertEqual(ties(c,g)['sign_ID'],16)
        self.assertFalse(ties(c,np.arange(256))['ID'])
    def test_rules(self):
        x=np.full((4,6),1000)
        x[:,0]=850
        self.assertEqual(gate(x)[0],'initial PASS')
        x[1,0]+=1
        self.assertEqual(gate(x)[0],'STOP')
        self.assertEqual(gate(x*0)[0],'HOLD')
if __name__=='__main__': unittest.main(verbosity=2)
