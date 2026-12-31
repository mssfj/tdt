"""Independent raw-to-seed cross-check on all 96 primary blocks."""
from aggregate import *
import math,tarfile
from fractions import Fraction
def check():
    costs=read('cost')
    assert costs['cpu']<=7200
    rows=list(records())
    assert len(rows)==168
    design=read('design')['blocks']
    counts=[]
    for r in rows:
        i=r['i']
        b=design[i]
        d=r['d']
        assert set(r['v'])==set(d['ABC'])|({str(d['r0pick'])} if d['r0pick']!=None else set())
        for m in r['v'].values():assert m['d']==m['wc']-m['cw'] and math.isfinite(m['ce'])
        counts.append(dict(i=i,stage=r['stage'],seed=r['seed'],layer=r['layer'],rep=r['rep'],
            mode='all' if b['mode'] else 'open',physical=len(b['old'])//2,flip_supply=d['supply'][0],
            zero_supply=d['supply'][1],birth_physical=d['supply'][2],n=d['n'],matched_birth=int('U' in d['groups']),
            r0accept=int(d['R0']['win']!=None),r0calls=1+len(d['R0']['pick']),abc_full=d['abc_full'],
            d_full=16*(1+len(r['v'])),extra_C1024=3*(len(d['ABC'])+1),
            r0_cpu=d['refcpu'],bc_cpu=d['bc_cpu'],abc_cpu=d['abc_cpu'],d_cpu=readD[str(i)]['seconds']))
    table('blocks',counts)
    assert sum(r['abc_full'] for r in counts)==costs['abc']
    assert sum(r['d_full'] for r in counts)==costs['D']
    seedstats=list(csv.DictReader(open('seeds.csv')))
    for s in range(3):
        rr=[r for r in rows if r['stage']=='late' and r['seed']==s]
        assert len(rr)==32 and all(r['n']==4 for r in rr)
        assert sorted(len(g) for g in groups(rr,'layer').values())==[4]*8
        for metric in ['pp','ce']:
            def value(r,q):
                v=r['v'][str(q)]
                return Fraction(v['wc']-v['cw'])*100/4096 if metric=='pp' else v['ce']
            effects=defaultdict(float)
            for t in ['F','Z']:
                ys=[]
                for r in rr:
                    seq=r['d']['groups'][t]
                    scores=r['d']['ABC']
                    j=min(seq,key=lambda q:(scores[str(q)]['B'],q))
                    v=value(r,j)
                    u=sum(value(r,q) for q in seq)/4
                    effects['G']+=(1 if t=='Z' else -1)*u/32
                    effects['R']+=(v-u)/64
                    ys.append((v,scores[str(j)]))
                for key,fn in [('H',lambda x:x['C']<0),('H1024',lambda x:x['C1024']<0),('Hvote',lambda x:x['C']<0 and sum(y<0 for y in x['parts'])>=3)]:
                    accepted=[v for v,x in ys if fn(x)]
                    effects[key]+=(sum(accepted)-len(accepted)*sum(v for v,x in ys)/32)/64
            for k,v in effects.items():
                row=next(x for x in seedstats if x['stage']=='late' and int(x['seed'])==s and x['effect']==k)
                assert math.isclose(float(row[metric]),float(v),abs_tol=1e-13)
    for key in 'GRH':
        a=[x for x in seedstats if x['stage']=='late' and x['effect']==key]
        ok=all(float(x['pp'])>0 for x in a) and sum(float(x['pp']) for x in a)>=.03 and sum(float(x['ce']) for x in a)<=0
        assert read('result')[key]['status']==('candidate' if ok else 'no')
    print('PASS 168 blocks, all D unions, primary availability 96/96, seed-level G/R/H/H1024/Hvote pp and CE, decision and cost')
if __name__=='__main__':
    readD=read('sealed')
    check()

