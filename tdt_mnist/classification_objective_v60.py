"""Forward-only finite edge comparison of CE plus full-training error rate."""
import torch
import torch.nn.functional as F
from experiment_v59 import OFF,SHAPES
from forward_coordinate_engine_v2 import model_forward
from full_batch_exact_engine import FullBatchExactEngine
from full_training_evaluator import FullTrainingEvaluator

def losses(logits,labels,weight):
    return F.cross_entropy(logits,labels,reduction='none')+weight*(logits.argmax(-1)!=labels).float()
class ClassificationEngine(FullBatchExactEngine):
    def __init__(self,*args,error_weight=1.,**kwargs):
        self.error_weight=error_weight;super().__init__(*args,**kwargs)
    def loss(self,logits):
        return (losses(logits,self.y,self.error_weight)*self.mask).sum()/self.mask.sum()
class ClassificationEvaluator(FullTrainingEvaluator):
    def __init__(self,p,batch=8192,error_weight=1.):
        self.error_weight=error_weight;super().__init__(p,batch)
    def run(self):
        result=[]
        for j in range(self.p):
            m=[self.weights[j,OFF[i]:OFF[i+1]].view(shape) for i,shape in enumerate(SHAPES)]
            value=losses(model_forward(self.x[j],m,'silu'),self.y[j],self.error_weight)
            result.append((value*self.mask).sum()/self.mask.sum())
        return torch.stack(result)
