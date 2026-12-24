"""Fine-tune last attention with cached states. Preserve the rest of the decoder."""
from bahasa31 import *
folder=Path(sys.argv[1])
model=load(folder/'linear.gguf')
tok=sp.SentencePieceProcessor(model_file=str(folder/'vocab.model'))
model.requires_grad_(False)
torch.manual_seed(311)
layer=model.blk[-1]
def rot(n):
    a=torch.outer(torch.arange(n),10000**(-torch.arange(0,64,2)/64))
    return a.cos(),a.sin()
@torch.no_grad()
def cache():
    batches=[];labels=[];counts=Counter()
    for g,q,a in selected(True):
        p='Tanya: '+q+'\nJawab:'
        prompt=[1]+tok.encode(p)
        seq=[1]+tok.encode(p+' '+a)+[2]
        if seq[:len(prompt)]!=prompt:continue
        counts[g]+=1
        batches.append(torch.tensor(seq[:-1]))
        labels.append(torch.tensor([-1]*(len(prompt)-1)+seq[len(prompt):]))
    print(counts,len(labels))
    inputs=nn.utils.rnn.pad_sequence(batches,batch_first=True)
    truth=nn.utils.rnn.pad_sequence(labels,batch_first=True,padding_value=-1)
    feats=[]
    for i,batch in enumerate(inputs.split(32)):
        n=int((batch!=0).sum(1).max())
        z=model.token_embd(batch[:,:n])
        c,s=rot(n)
        for blk in model.blk[:-1]:z=blk(z,c,s)
        feats.append(F.pad(z,(0,0,0,inputs.size(1)-n)))
        if i%20==0:print('cached',i*32)
    return torch.cat(feats),truth,inputs
file=folder/'hidden.pt'
if not file.exists():torch.save(cache(),file)
X,Y,T=torch.load(file,weights_only=True)
classes=Y[Y>=0].unique()
W=model.output.weight[classes]
print(X.shape,W.shape)
def tune():
    # Compute attention for selected answer positions only. All prefix keys remain visible.
    B,N,_=X.shape
    c,s=rot(N)
    mask=Y>=0
    begin=mask.long().argmax(1)
    length=mask.sum(1)
    params=[layer.attn_q.weight,layer.attn_k.weight]
    for w in params:w.requires_grad_(True)
    optim=torch.optim.AdamW(params,lr=.001)
    for epoch in range(4):
        correct=0;total=0
        for ids in torch.randperm(B).split(48):
            b=len(ids)
            pos=begin[ids,None]+(torch.rand(b,3)*length[ids,None]).long()
            pos[:,0]=begin[ids]
            pos[:,1]=begin[ids]+1
            rows=torch.arange(b)[:,None]
            n=int(pos.max())+1
            x=X[ids,:n];z=layer.attn_norm(x)
            def rotate(t,cos,sin):
                a,d=t[...,::2],t[...,1::2]
                return torch.stack([a*cos-d*sin,a*sin+d*cos],-1).flatten(-2)
            q=rotate(layer.attn_q(z[rows,pos]).reshape(b,3,H,64),c[pos][:,:,None],s[pos][:,:,None])
            k=rotate(layer.attn_k(z).reshape(b,n,H,64),c[:n,None],s[:n,None])
            v=layer.attn_v(z).reshape(b,n,H,64)
            allowed=torch.arange(n)[None,None,:]<=pos[:,:,None]
            attn=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),attn_mask=allowed[:,None])
            r=x[rows,pos]+layer.attn_output(attn.transpose(1,2).reshape(b,3,D))
            h=layer.ffn_norm(r)
            u=model.output_norm(r+layer.ffn_down(F.silu(layer.ffn_gate(h))*layer.ffn_up(h)))
            logits=u@W.T
            ref=torch.searchsorted(classes,Y[ids[:,None],pos])
            ce=F.cross_entropy(logits.flatten(0,1),ref.flatten(),reduction='none').view(b,3)
            loss=(ce*torch.tensor([2.,1.,1.])).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.)
            optim.step()
            correct+=int((logits[:,0].argmax(1)==ref[:,0]).sum())
            total+=b
        print('epoch',epoch,'first',correct,total)
        torch.save(model.state_dict(),folder/'attention.pt')
tune()
with torch.no_grad():
    A=[];y=[];f=[];Z=[]
    for x,targets in zip(X.split(24),Y.split(24)):
        n=int((targets>=0).nonzero()[:,1].max())+1
        out=model.output_norm(layer(x[:,:n],*rot(n)))
        truth=targets[:,:n];mask=truth>=0
        A.append(out[mask]);y.append(truth[mask]);f.append((mask.cumsum(1)==1)[mask])
        Z.append(out[~mask][::12])
    torch.save((torch.cat(A),torch.cat(y),torch.cat(f),torch.cat(Z)),folder/'broad.pt')
