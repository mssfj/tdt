"""Integrity and decision tests. Run after the report and completion barrier."""
import unittest,csv
from run import *
from report import gate
class Tests(unittest.TestCase):
    def test_ties_and_thresholds(self):
        self.assertEqual(rankers([],{}),{p:[None,False] for p in policies})
        v={j:dict(d=0,g=0,A=1,B=1) for j in (5,2)}
        self.assertEqual(rankers([5,2],v),{p:[2,False] for p in policies})
        v[5].update(g=.1,B=.9)
        self.assertEqual(rankers([5,2],v),dict(R0=[5,True],RA=[2,False],RB=[5,True]))
        a=dict(pp=.05,ce=0)
        self.assertEqual(gate([a]*3,128),'planning candidate')
        self.assertEqual(gate([a]*3,64),'INCONCLUSIVE')
        for k,z in [('pp',.04999),('pp',0),('ce',1e-8)]:
            self.assertEqual(gate([a,a,{**a,k:z}],128),'STOP')
        self.assertEqual(schedule(100,.1,1,1)[:2],(128,16))
        self.assertEqual(schedule(100,3,6,1)[:2],(128,32))
        self.assertEqual(schedule(100,4,1,1)[:2],(64,32))
        with self.assertRaises(RuntimeError):schedule(100,9,1,1)
    def test_design(self):
        pl=read('plan.json')
        hold=set(pl['hold'])
        self.assertEqual(len(hold),5120)
        self.assertTrue(hold<=set(train))
        avail=set(train)-hold
        for seq in pl['blocks'].values():
            for i in range(0,128,16):self.assertEqual(sorted(b['l'] for b in seq[i:i+16]),list(range(16)))
            for b in seq:
                self.assertEqual(len(set(b['ids'])),512)
                self.assertTrue(set(b['ids'])<=avail)
                self.assertEqual(hashbuf(np.asarray(b['ids']).tobytes()),b['ids_sha'])
    def test_trajectories(self):
        plan0=read('plan.json')
        for name in read('complete.json')['branches']:
            s,r,p=name.split('-')
            net,h=fork(int(s))
            rows=read('traj-'+name+'.json')['rows']
            for item,row in zip(plan0['blocks'][s+'-'+r],rows):
                t,l=item['t'],item['l']
                self.assertEqual((row['t'],row['l'],row['ids_sha']),(t,l,item['ids_sha']))
                self.assertEqual(net.digest(),row['before'])
                self.assertTrue(row['mode'])
                es=pool(net.codes[l].numpy(),l,True,rng(item['poolseed'],2,t))[1]
                self.assertEqual([list(e) for e in es],row['edges'])
                scores=row['scores']
                reps=[max([q,q+1],key=lambda v:scores[v]) for q in range(0,len(es),2)]
                pick=sorted(reps,key=lambda v:-scores[v])[:4]
                self.assertEqual(pick,row['pick'])
                stats=row['stats']
                for pol in policies:
                    def key(q):
                        v=stats[str(q)]
                        return (-v['d'],-v['g'],q) if pol=='R0' else (v[pol[1]],q)
                    win=min(pick,key=key,default=None)
                    v=stats.get(str(win),dict(d=0,g=0))
                    ok=v['d']>0 or v['d']==0 and v['g']>0
                    self.assertEqual([win,ok],row['choices'][pol])
                q,accepted=row['choices'][p]
                if accepted:
                    self.assertEqual(row['change'],list(es[q]))
                    self.assertEqual(row['old'],int(net.codes[l][es[q][1],es[q][2]]))
                    commit(net,es[q])
                else:self.assertIsNone(row['change'])
                h['last'][l]=h['last'][l][-199:]+[int(not accepted)]
                self.assertEqual(row['history_sha'],hashbuf(bytes(sum(h['last'],[]))))
                self.assertEqual(row['after'],net.digest())
            self.assertTrue(np.array_equal(flat(net).numpy(),np.load('end-'+name+'.npy')))
    def test_gate_from_raw(self):
        pl=read('plan.json')
        ids=pl['hold'][:4096]
        x,_=prepare(im,labels,ids)
        y=labels[ids]
        data=np.load('predictions.npz')
        done=read('complete.json')
        result=read('result.json')
        self.assertLessEqual(done['cpu'],7200)
        def evaluate(name):
            z=data[name+'-end']
            s=int(name[0])
            net=state(s,codes=torch.from_numpy(np.load('end-'+name+'.npy')))
            self.assertTrue(np.array_equal(z,forward(net,x).numpy()))
            v=z.astype(float)
            loss=np.logaddexp.reduce(v,axis=1)-v[np.arange(len(y)),y]
            return int((v.argmax(1)==y).sum()),loss.mean()
        stats={n:evaluate(n) for n in done['branches']}
        for row in result['contrasts']:
            a,b=row['contrast'].split('-')
            diffs=np.array([[np.subtract(stats[f'{s}-{r}-{a}'],stats[f'{s}-{r}-{b}']) for r in range(2)] for s in range(3)])
            self.assertAlmostEqual(row['pp'],diffs[:,:,0].mean()*100/4096,12)
            self.assertAlmostEqual(row['ce'],diffs[:,:,1].mean(),12)
            if b=='R0':
                passed=diffs[:,:,0].sum()>=13 and all(diffs[:,:,0].sum(axis=1)>0) and diffs[:,:,1].sum()<=0
                if read('budget.json')['n']==128:self.assertEqual(passed,row['decision']=='planning candidate')
if __name__=='__main__':unittest.main(verbosity=2)

