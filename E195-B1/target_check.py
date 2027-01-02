from run import *
# Independent target reconstruction via logit increments, without model.target.
def check(t,s):
    r=json.load(open(f'raw/{t}-{s}.json'))
    f=np.load(f'raw/{t}-{s}.npz')
    x,y=f['x'],f['y']
    u,w,_=banks(f['student'],f['edges'])
    rho=r['rho']
    for a in r['cohorts']:
        i,j=a['stay']['p']
        for step in a['main']['steps']:
            h=np.rint(np.maximum(x@u[i].T/2,0))
            z=h@w[j].T/2
            target=h.copy()
            for l in range(8):
                delta=np.array([0,-1,1])
                z3=z+delta[:,None,None]*w[j,:,l]/2
                if t:
                    v=-np.log(softmax(z3/4,axis=2)[:,np.arange(len(y)),y])
                else:v=np.square(z3-y).mean(2)
                v+=rho/2*delta[:,None]**2
                v[1,h[:,l]==0]=np.inf
                # Reconcile FP ties only if the selected ternary state changes.
                b=v.argmin(0)
                target[:,l]+=delta[b]
                z=z3[b,np.arange(len(y))]
            zall=np.maximum(0,np.rint(x@u.transpose(0,2,1)/2))
            distances=np.square(zall-target).sum((1,2))
            assert distances[step['p'][0]]==distances.min()
            assert abs(np.sqrt(distances[i]/h.size)-step['rms'])<1e-10
            i,j=step['p']
for t in (0,1):
    for s in range(195100,195132):check(t,s)
print('PASS independent main T and projection, 640 rounds',cpu())
