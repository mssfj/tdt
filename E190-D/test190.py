"""Cross-check the frozen plan, reference and secondary gates without reading D."""
import unittest
from run190 import *
from aggregate import gate,valid
class Frozen(unittest.TestCase):
    def test_design(self):
        pp=read('design.json')['blocks']
        self.assertEqual(len(pp),168)
        self.assertEqual(sum(b['pilot'] for b in pp),12)
        seeds=set()
        for b,spec0 in zip(pp,spec(),strict=True):
            for k,v in spec0.items():self.assertEqual(b[k],v)
            self.assertNotIn(b['seed'],seeds)
            seeds.add(b['seed'])
            ids=np.array(b['ids'])
            self.assertEqual(len(set(ids)),5632)
            self.assertTrue(np.isin(ids,train).all())
            self.assertEqual(hashbuf(ids.tobytes()),b['ids_sha'])
            self.assertEqual(hashbuf(im[ids].tobytes()),b['image_sha'])
            self.assertTrue(all(n>0 for n in b['exposure']))
            if b['pilot']:self.assertTrue(b['stage']=='late' and b['r']<2)
        for h in stages:
            for s in range(3):
                ll=[b['l'] for b in pp if b['stage']==h and b['s']==s and b['r']==0]
                self.assertEqual(len(set(ll)),8)
                self.assertEqual([sum(i<=l<=j for l in ll) for i,j in [(0,0),(1,5),(6,9),(10,14),(15,15)]],[1,2,2,2,1])
    def test_reference_and_selection(self):
        for b,d in zip(read('design.json')['blocks'],read('decisions.json'),strict=True):
            edges=b['draw'][1]
            w=b['old']
            score=d['scores']
            ids=sorted(range(len(edges)),key=lambda i:(-score[i],i))
            flips=[i for i in ids if w[i]*edges[i][-1]==-1][:4]
            self.assertEqual(flips,d['groups']['F'])
            self.assertEqual(len(flips),d['n'])
            if not b['mode']:self.assertEqual(d['n'],0)
            for f,z in zip(flips,d['groups']['Z'],strict=True):
                self.assertEqual(edges[f][:3],edges[z][:3])
                self.assertEqual(edges[z][3],0)
            r=d['R0']
            pick=[]
            for i in ids:
                if not any(edges[q][:3]==edges[i][:3] for q in pick):pick.append(i)
                if len(pick)==4:break
            # Equal scores follow first physical pool position in E188.
            rep=[max([q,q+1],key=lambda x:score[x]) for q in range(0,len(edges),2)]
            self.assertEqual(sorted(rep,key=lambda q:-score[q])[:4],r['pick'])
            if pick:self.assertEqual(choose(r['pick'],r['count'],r['g']),r['win'])
            for t,seq in d['groups'].items():
                if not seq:continue
                self.assertEqual(len(seq),d['n'])
                j=min(seq,key=lambda q:(d['ABC'][str(q)]['B'],q))
                self.assertEqual(j,d['leaders'][t])
                for q in seq:
                    m=d['ABC'][str(q)]
                    self.assertAlmostEqual(sum(m['parts'])/4,m['C'],places=12)
                    self.assertEqual(m['gates'],[m['C']<0,m['C1024']<0,m['C']<0 and sum(x<0 for x in m['parts'])>=3])
                self.assertEqual(d['gates'][t],d['ABC'][str(j)]['gates'])
    def test_thresholds(self):
        for n in (16,32):
            self.assertTrue(valid(math.ceil(n*.8),n,8))
            self.assertFalse(valid(math.floor(n*.8),n,8))
            self.assertFalse(valid(n,n,7))
        self.assertEqual([budget(0,u) for u in (40,50,100,200)],[168,96,48,0])
        x=dict(valid=True,pp=.01,ce=0)
        self.assertEqual(gate([x]*3),'candidate')
        self.assertEqual(gate([x,x]),'INCONCLUSIVE')
        for k,v in [('ce',1e-9),('pp',0),('pp',.009)]:
            self.assertEqual(gate([x,x,{**x,k:v}]),'no')
if __name__=='__main__':unittest.main(verbosity=2)

