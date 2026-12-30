import run
from run import root,save,Path,json,time,traceback
capacity=json.loads(Path('capacity.json').read_text())
def remaining(net,cp,stage,s,l,train,original):
    path=root/f'{stage}-{s}-{l}'
    if (path/'row.json').exists():
        assert json.loads((path/'status.json').read_text())['state']=='complete'
        return
    count=capacity[f's{s}-{stage}-{l}'][0]
    if count<128:
        path.mkdir(exist_ok=True)
        save(path/'missing.json',dict(state='infeasible',zero_edges=count,required=128))
        print('infeasible',path,count,flush=True)
        return
    original_unit(net,cp,stage,s,l,train,original)
original_unit=run.unit
run.unit=remaining
try:
    run.main()
except BaseException:
    save(root/'resume.json',dict(error=traceback.format_exc(),elapsed=time.monotonic()-run.start))
    raise
save(root/'resume.json',dict(state='finished_with_missing',elapsed=run.clock()-run.start))
