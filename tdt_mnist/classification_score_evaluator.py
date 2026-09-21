"""Ordinary forward candidate score: CE plus weighted classification error."""
import torch
import torch.nn.functional as F
from activation_evaluator import ActivationEvaluator
from experiment_v59 import OFF,SHAPES
from forward_coordinate_engine_v2 import model_forward

def classification_score(logits,labels,penalty):
    ce=F.cross_entropy(logits,labels)
    if penalty==0:return ce
    return ce+penalty*(logits.argmax(-1)!=labels).float().mean()

class ClassificationScoreEvaluator(ActivationEvaluator):
    def __init__(self,*args,penalty=0.,**kwargs):
        assert penalty>=0;self.penalty=penalty;super().__init__(*args,**kwargs)
    def run(self):
        values=[]
        for j in range(self.p):
            mats=[self.weights[j,OFF[i]:OFF[i+1]].view(shape) for i,shape in enumerate(SHAPES)]
            logits=model_forward(self.x[j],mats,self.activation)
            values.append(classification_score(logits,self.y[j],self.penalty))
        return torch.stack(values)
