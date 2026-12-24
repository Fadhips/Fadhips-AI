"""Fit a regularized output projection on complete short Indonesian answers."""
from medium30 import *
folder=Path(sys.argv[1])
tok=sp.SentencePieceProcessor(model_file=str(folder/'vocab.model'))
model=Model()
model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
saved=model.output
model.output=nn.Identity()
@torch.no_grad()
def features():
    X=[];Y=[];seen=set()
    for line in (root/'data.txt').read_text().splitlines():
        q,a=line.split('|',1)
        if int(hashlib.sha256(q.strip().lower().encode()).hexdigest(),16)%20==1 or q in seen:continue
        prefix='Tanya: '+q+'\nJawab:'
        p=[1]+tok.encode(prefix)
        seq=[1]+tok.encode(prefix+' '+a)+[2]
        if len(seq)>42 or seq[:len(p)]!=p:continue
        seen.add(q)
        X.append(seq[:-1]);Y.append((len(p)-1,seq[len(p):]))
        if len(X)==40:break
    A=[];B=[]
    for i in range(0,len(X),12):
        batch=nn.utils.rnn.pad_sequence([torch.tensor(x) for x in X[i:i+12]],batch_first=True)
        out=model(batch)
        for y,(start,answer) in zip(out,Y[i:i+12]):
            A.append(y[start:start+len(answer)])
            B.extend(answer)
    print('questions',len(X),'answer positions',len(B))
    return torch.cat(A).double(),torch.tensor(B)
with torch.no_grad():
    X,y=features()
    W=saved.weight
    classes,idx=y.unique(return_inverse=True)
    base=X.float()@W.T
    print('before',float((base.argmax(1)==y).float().mean()))
    # Multiclass margin updates with a regularized least-squares preconditioner.
    # Constrain changes at other positions with prompts from the training split.
    context=[]
    for line in (root/'data.txt').read_text().splitlines()[110:180]:
        q,a=line.split('|',1)
        if int(hashlib.sha256(q.strip().lower().encode()).hexdigest(),16)%20!=1:
            context.extend([1]+tok.encode('Tanya: '+q+'\nJawab: '+a)+[2])
    z=model(torch.tensor(context[:768]).view(-1,64)).reshape(-1,D).double()
    P=torch.linalg.solve(X.T@X+.10*z.T@z+2*torch.eye(D),X.T)
    score=base[:,classes].double()
    base[:,classes]=-1e9
    other=base.amax(1)
    ids=torch.arange(len(y))
    delta=torch.zeros(D,len(classes),dtype=torch.double)
    for i in range(25):
        pred=score+X@delta
        correct=pred[ids,idx].clone()
        pred[ids,idx]=-1e9
        val,k=pred.max(1)
        gap=(torch.maximum(other,val)+.85-correct).clamp_min(0)
        if gap.max()<.1:break
        diff=torch.zeros_like(pred)
        diff[ids,k]=-gap*(val>=other)*.45
        diff[ids,idx]=gap*.85
        delta+=P@diff
    W[classes]+=delta.T.float()
    model.output=saved
    print('after',float(((X.float()@W.T).argmax(1)==y).float().mean()))
    torch.save(model.state_dict(),folder/'aligned.pt')
