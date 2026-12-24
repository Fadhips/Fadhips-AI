"""Regularized multiclass margin fit. Update only output rows for answer tokens."""
from bahasa31 import load
from pathlib import Path
import sys,torch
folder=Path(sys.argv[1])
model=load(sys.argv[2])
X,y,first,Z=torch.load(folder/'features.pt',map_location='cpu',weights_only=True)
full=len(sys.argv)>4 and sys.argv[4]=='full'
if full or len(sys.argv)>4 and sys.argv[4]=='attention':
    model.load_state_dict(torch.load(folder/'attention.pt',weights_only=True))
    X,y,first,prefix=torch.load(folder/'broad.pt',weights_only=True)
    Z=torch.cat([Z,prefix[:1500]])
    keep=first|(torch.arange(len(y))%(1 if full else 4)==0)
    X,y,first=X[keep],y[keep],first[keep]
W=model.output.weight.detach()
classes,idx=y.unique(return_inverse=True)
score=X@W[classes].T
other=[]
for part in X.split(256):
    scores=part@W.T
    scores[:,classes]=-1e9
    other.append(scores.amax(1))
other=torch.cat(other)
print('examples,dimensions,classes',X.shape,len(classes))
reg=float(sys.argv[3]) if len(sys.argv)>3 else .2
P=torch.linalg.solve((X.T@X+reg*Z.T@Z+3*torch.eye(X.shape[1])).double(),X.T.double()).float()
ids=torch.arange(len(y))
delta=torch.zeros_like(W[classes].T)
steps=95 if full else 40
for i in range(steps+1):
    pred=score+X@delta
    correct=pred[ids,idx].clone()
    pred[ids,idx]=-1e9
    val,k=pred.max(1)
    margin=correct-torch.maximum(other,val)
    if i%10==0:print(i,'first',float((margin[first]>0).float().mean()),'next',float((margin[~first]>0).float().mean()))
    if i==steps:break
    gap=(1.2-margin).clamp_min(0)
    diff=torch.zeros_like(pred)
    diff[ids,k]=-gap*(val>=other)*.45
    diff[ids,idx]=gap*.85
    if full and i>=12:
        active=(gap>.005).nonzero().flatten()
        delta+=P[:,active]@diff[active]
    else:delta+=P@diff
W[classes]+=delta.T
assert torch.isfinite(W).all()
torch.save(model.state_dict(),folder/'aligned.pt')
