from legacy import parent
from audit import *
resource.setrlimit(resource.RLIMIT_CPU,(1200,1201))
late=[40,107,110]
def save_parent(s,k,snap):
    c,exp,mode=snap
    path=f'p{s}-{k}.npz'
    np.savez(path,codes=c.numpy(),exp=exp,mode=mode)
    digest=state(s,codes=c).digest()
    proof=read(f'legacy{s}.json') if k==3600 else read(f'proof{s}.json')[str(k)]
    assert proof['digest']==digest
    return dict(path=path,digest=digest,archive=sha(path),source=proof.get('sha256',sha(root/'v2'/f'tdt{s}'/'steps.jsonl')))
if __name__=='__main__':
    sources={}
    for s in range(3):
        snaps=replay(s)
        for k in (late[s],29,31):
            sources[f'{s}-{k}']=save_parent(s,k,snaps[s,k])
    assert Path('133.zip').exists()
    for s in range(3):
        sources[f'{s}-3600']=save_parent(s,3600,parent(s))
    write('sources',sources)
    write('prep_cost',dict(seconds=cpu(),train_sha=hashbuf(train.tobytes()),raw=RAW,torch=torch.__version__,numpy=np.__version__))

