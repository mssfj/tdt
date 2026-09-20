"""Training/validation fit diagnosis of existing checkpoints; no optimization/test."""
from pathlib import Path
import json,hashlib,time
import torch
from experiment_v59 import HERE,setup,datasets,initial,dump
from activation_evaluator import evaluate_activation
ROOT=HERE/'results/e69r2-v60-20260920'
@torch.no_grad()
def main():
    ROOT.mkdir(parents=True,exist_ok=False)
    refs={
      'ste_s0':HERE/'results/e23-e30-v59-20260915/runs/E24-fixed-s0/best.pt',
      'direct_s0':HERE/'results/e23-e30-v59-20260915/runs/E28-fullbatch-156000-s0/best.pt',
      'moment_s0':HERE/'results/e67r2-v60-20260920/trajectories/s0/best.pt',
      'late_small_radius_s0':HERE/'results/e68-v60-20260920/screen/b8192_r001-s0/best.pt'}
    assert all(p.is_file() for p in refs.values())
    setup();data=datasets()
    rows=[];fixed=initial(0)[1]
    for name,p in refs.items():
        ck=torch.load(p,map_location='cpu',weights_only=False);c,s=ck['codes'],ck['scales']
        assert c.dtype==torch.int8 and c.numel()==99954 and bool((c.abs()<=1).all()) and torch.equal(s,fixed)
        start=time.perf_counter();train=evaluate_activation(c,s,data[0],'relu');val=evaluate_activation(c,s,data[1],'relu')
        assert abs(val['loss']-ck['validation']['loss'])<1e-6 and val['accuracy']==ck['validation']['accuracy']
        row=dict(model=name,source=str(p),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),train=train,validation=val,seconds=time.perf_counter()-start)
        rows.append(row);print(name,train,val,flush=True)
    dump(ROOT/'diagnosis.json',dict(rows=rows,test_evaluations=0,weights_unchanged=True))
    (ROOT/'source.py').write_bytes(Path(__file__).read_bytes())
    lines=['# E69 学習データ適合とvalidationの診断','','既存モデルの評価のみで重み更新なし。9x10・99954三値重み・16層・ReLU・A8・固定scaleが共通。全モデルのscaleがseed0初期値と一致、validation再評価が保存値と一致することを確認。test0。','','|モデル|train精度|validation精度|train CE|validation CE|','|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"|{r['model']}|{100*r['train']['accuracy']:.3f}%|{100*r['validation']['accuracy']:.2f}%|{r['train']['loss']:.6f}|{r['validation']['loss']:.6f}|")
    lines+=['','この比較は学習データへの適合不足と汎化差を診断するもので、原因の唯一性や改善手法の成功を証明するものではない。STE対照は公式v5.9アーカイブからbest/summaryを復元し、元のvalidation値との一致を検証した。']
    (HERE.parent/'doc/TDT-v6.0_E69_適合診断.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
