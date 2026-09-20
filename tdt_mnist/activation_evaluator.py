"""Ordinary FP32 activation-specific scoring; no surrogate in acceptance or validation."""
import torch
import torch.nn.functional as F
from experiment_v59 import CandidateEvaluator,OFF,SHAPES,matrices
from forward_coordinate_engine_v2 import model_forward
class ActivationEvaluator(CandidateEvaluator):
    def __init__(self,p,batch,gain=.5,sequential=True,activation='relu'):
        assert gain==.5 and sequential
        self.activation=activation
        super().__init__(p,batch,gain,sequential=True)
    def run(self):
        outputs=[]
        for j in range(self.p):
            mats=[self.weights[j,OFF[i]:OFF[i+1]].view(shape) for i,shape in enumerate(SHAPES)]
            outputs.append(F.cross_entropy(model_forward(self.x[j],mats,self.activation),self.y[j]))
        return torch.stack(outputs)
@torch.no_grad()
def evaluate_activation(codes,scales,data,activation):
    mats=matrices(codes.cuda(),scales.cuda());x,y=data;total=correct=0
    for start in range(0,len(x),256):
        logits=model_forward(x[start:start+256],mats,activation)
        total+=float(F.cross_entropy(logits,y[start:start+256],reduction='sum'))
        correct+=int((logits.argmax(-1)==y[start:start+256]).sum())
    return dict(loss=total/len(x),accuracy=correct/len(x),n=len(x))
