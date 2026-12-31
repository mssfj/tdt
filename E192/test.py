"""Post-seal verification, separate from the blind run."""
import unittest,csv
from run import *
import report
class Verification(unittest.TestCase):
    def test_plan(self):
        pl=read('plan.json')
        hold=set(pl['hold'])
        self.assertEqual(len(hold),5120)
        self.assertTrue(hold<=set(train))
        self.assertNotEqual(pl['hold'],read('ref/plan.json')['hold'] if Path('ref/plan.json').exists() else [])
        avail=set(train)-hold
        for seq in pl['blocks'].values():
            self.assertEqual(len(seq),1152)
            for i in range(0,1152,16):
                self.assertEqual(sorted(v['l'] for v in seq[i:i+16]),list(range(16)))
            for b in seq:
                self.assertEqual(len(set(b['ids'])),512)
                self.assertTrue(set(b['ids'])<=avail)
                self.assertEqual(b['ids_sha'],sig(np.array(b['ids'])))
    def test_budget(self):
        pre=read('lazy.json')
        self.assertLessEqual(pre['cpu'],180)
        if pre['adopt']:
            self.assertEqual(pre['passed'],768)
            self.assertLess(pre['lazy'],pre['original'])
        cal=read('calibration.json')
        self.assertEqual(cal['lazy'],pre['adopt'])
        a=[x for x in cal['checks'] if x['name'].endswith('R0')]
        self.assertAlmostEqual(cal['C'],sum(x['cpu'] for x in a)*1024/sum(x['n'] for x in a))
        tr=read('training.json')
        self.assertEqual(len(tr['paths']),18)
        self.assertEqual(tr['ref_trials'],sum(x['n'] for k,x in tr['paths'].items() if k.endswith('R0')))
        for key,x in tr['paths'].items():
            rows=read('log-'+key+'.json')['blocks']
            self.assertEqual([v['n'] for v in rows],list(range(16,x['n']+1,16)))
            self.assertTrue(all(a['cpu']<b['cpu'] for a,b in zip(rows,rows[1:])))
            self.assertTrue(1024<=x['n']<=1152)
            if x['n']>1024:self.assertLess(rows[-2]['cpu'],cal['C'])
            if x['n']<1152:self.assertGreaterEqual(x['cpu'],cal['C'])
            n=max([0]+[v['n'] for v in rows if v['cpu']<=cal['C']])
            self.assertEqual(x['equal'],n)
            self.assertEqual(x['valid'],n>0 and rows[n//16-1]['cpu']>=.95*cal['C'])
    def test_replay(self):
        tr=read('training.json')
        for name,path in tr['paths'].items():
            s,r,p=name.split('-')
            net,h=fork(int(s))
            self.assertEqual(path['log_sha'],sha('log-'+name+'.json'))
            self.assertEqual(path['weights_sha'],sha('states-'+name+'.npz'))
            f=read('log-'+name+'.json')
            with np.load('states-'+name+'.npz') as a:codes=a['codes']
            for i,row in enumerate(f['rows']):
                choices=row['pick']
                self.assertEqual(len({tuple(v[:3]) for v in row['top']}),len(choices))
                def rank(q):
                    m=row['stats'][str(q)]
                    return (-m['dg'][0],-m['dg'][1],q) if p=='R0' else (m['ce'],q)
                q=min(choices,key=rank,default=None)
                self.assertEqual(q,row['leader'])
                ok=q!=None and row['stats'][str(q)]['dg']>[0,0]
                self.assertEqual(ok,row['accept'])
                if ok:
                    self.assertEqual(row['change'],row['top'][choices.index(q)])
                    self.assertEqual(row['old'],validate(net,[row['change']])[0][-1])
                    commit(net,row['change'])
                else:self.assertIsNone(row['change'])
                l=row['l']
                h['last'][l]=h['last'][l][-199:]+[int(not ok)]
                self.assertEqual(row['history_sha'],hashbuf(bytes(sum(h['last'],[]))))
                self.assertEqual(row['version'],net.version)
                self.assertEqual(row['digest'],net.digest())
                self.assertEqual(row['age'],h['age']+i+1)
                self.assertTrue(row['mode'])
                if i%16==15:
                    cp=f['blocks'][i//16]
                    self.assertEqual(cp['history'],h['last'])
                    self.assertTrue(np.array_equal(flat(net).numpy(),codes[i//16]))
                    self.assertEqual(cp['digest'],net.digest())
    def test_raw(self):
        seal=report.load_seal()
        ids=np.array(read('plan.json')['hold'][:4096])
        x,y=prepare(im,labels,ids)
        yy=y.numpy()
        data={}
        for key,f in seal['files'].items():
            if not key.startswith('D-'):continue
            s,r,p=key[2:].split('-')
            with np.load('states-'+key[2:]+'.npz') as a:w=a['codes']
            with np.load(key+'.npz') as a:pred,loss=a['pred'],a['nll']
            for j,(point,n) in enumerate(f['points'].items()):
                if point in ('n1024','cost','n128','parent'):
                    net=state(int(s),codes=torch.from_numpy(w[n//16-1])) if n else fork(int(s))[0]
                    z=forward(net,x).numpy().astype(float)
                    self.assertTrue(np.array_equal(pred[j],z.argmax(1)))
                    self.assertTrue(np.allclose(loss[j],np.logaddexp.reduce(z,axis=1)-z[np.arange(4096),yy],rtol=0,atol=1e-12))
                    data[key[2:],point]=(int((pred[j]==yy).sum()),float(loss[j].mean()))
        result=read('result.json')
        for p in ['RA','RB']:
            row=result['gates'][p]
            good=[]
            for k,lhs,base,rhs in [('A','n1024','R0','n1024'),('B','cost','R0','cost'),('C','cost',p,'parent'),('D','n1024',p,'n128')]:
                diffs=np.array([[np.subtract(data[f'{s}-{r}-{p}',lhs],data[f'{s}-{r}-{base}',rhs]) for r in range(2)] for s in range(3)])
                n=diffs[:,:,0].sum()
                self.assertAlmostEqual(row[k]['pp'],n*100/(6*4096),12)
                self.assertAlmostEqual(row[k]['ce'],diffs[:,:,1].mean(),12)
                if k!='D':good.append(n>=13 and (diffs[:,:,0].sum(axis=1)>0).sum()>=(2 if k=='C' else 3) and diffs[:,:,1].sum()<=0)
            expected='INCONCLUSIVE' if not row['valid'] else 'NO GO' if not all(good) or n<0 else 'GO' if n>=13 else 'STAB'
            self.assertEqual(row['status'],expected)
    def test_boundaries(self):
        self.assertEqual(report.label(False,True,True,True,.2),'INCONCLUSIVE')
        self.assertEqual(report.label(True,True,True,True,.05),'GO')
        self.assertEqual(report.label(True,True,True,True,0),'STAB')
        self.assertEqual(report.label(True,True,True,True,.04999),'STAB')
        self.assertEqual(report.label(True,True,True,True,-.001),'NO GO')
        self.assertEqual(report.label(True,True,False,True,.2),'NO GO')
        for p in policies:
            self.assertEqual(decide([6,2],{q:dict(dg=[0,0],ce=1.) for q in (6,2)},p),(2,False))
            self.assertEqual(decide([],{},p),(None,False))
if __name__=='__main__':
    prior=read('analysis_cost.json')['cumulative']
    cap=int(3600-prior)
    resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
    result=unittest.main(verbosity=2,exit=False)
    assert result.result.wasSuccessful()
    write('cost',dict(cpu=prior+cpu(),hours=(prior+cpu())/3600,verify=cpu(),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

