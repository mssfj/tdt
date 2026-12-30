"""Fresh replay with the same fixed pools. Use an empty results directory."""
import run
from run import Path,root,json,save
assert not any(root.iterdir())
capacity=json.loads(Path('capacity.json').read_text())
original=run.unit
def feasible(net,cp,stage,s,l,train,indices):
    if stage!='initial':
        count=capacity[f's{s}-{stage}-{l}'][0]
        if count<128:
            path=root/f'{stage}-{s}-{l}'
            path.mkdir()
            save(path/'missing.json',dict(state='infeasible',zero_edges=count,required=128))
            return
    original(net,cp,stage,s,l,train,indices)
run.unit=feasible
run.main()
save(root/'stop.json',dict(state='finished_with_missing',elapsed=run.clock()-run.start))
