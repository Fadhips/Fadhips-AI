"""Fadhips 2.0 CPU. Legacy coordinates frozen, expanded FFNs, BPE and positions trained."""
import json,hashlib,random,base64,sys,math
from pathlib import Path
import numpy as np
from lanjut import load
from fadhips import Fadhips,torch,nn
from torch.nn import functional as F

def project(data,records):
    # PPMI of neighbouring BPE tokens. Hash context columns to bound CPU memory.
    counts=np.zeros((8192,1024),dtype=np.float32)
    lens=[n for _,_,_,sizes in records for n in sizes]
    ends=np.cumsum(lens)
    assert ends[-1]==len(data)
    idx=np.arange(len(data),dtype=np.int32)
    for step in (1,2,3,4):
        valid=np.ones(len(data),dtype=bool)
        for i in range(step):valid[ends-1-i]=False
        left=idx[valid]
        a=data[left].astype(np.int32)
        b=data[left+step].astype(np.int32)
        for x,y in [(a,b),(b,a)]:
            bins=x*1024+(y*733)%1024
            counts+=np.bincount(bins,minlength=8192*1024).reshape(counts.shape)/step
    c=torch.from_numpy(counts)
    ppmi=(c*c.sum()/(c.sum(0)*c.sum(1,keepdim=True)).clamp_min(1)).clamp_min(1).log()
    u,s,v=torch.pca_lowrank(ppmi,q=160,niter=3,center=False)
    return F.normalize(u[:,:144]*s[:144].sqrt(),dim=-1)

def expand(old,path,semantic):
    net=Fadhips(8192,144,5,4096,1280)
    pairs=json.loads((path/'pairs.json').read_text())
    assert len(pairs)==7932
    masks={}
    with torch.no_grad():
        for k,w in net.named_parameters():
            src=old.state_dict()[k]
            if w.shape==src.shape:
                w.copy_(src)
                w.requires_grad_(False)
                continue
            slices=tuple(slice(0,i) for i in src.shape)
            if k=='position.weight':
                w.copy_(src.repeat(64,1))
                pos=torch.arange(4096)[:,None]
                w.add_(.06*torch.sin(pos/(10000**(torch.arange(144)[None,:]/144))))
            if 'linear2.weight' in k:w.zero_()
            if k=='head.1.bias':w.fill_(-1.6)
            w[slices].copy_(src)
            if k=='token.weight':
                for i in range(1024,8192):
                    a,b=pairs[i-260]
                    w[i].copy_(.5*(w[a]+w[b])+semantic[i]*4)
            if k=='head.1.weight':
                w[1024:].copy_(semantic[1024:]*.32)
            masks[k]=slices
    return net,masks

def features(net,ids):
    n=ids.shape[1]
    x=net.token(ids)+net.position(torch.arange(n))
    for layer in net.blocks:
        q,k,v=F.linear(layer.norm1(x),layer.self_attn.in_proj_weight,layer.self_attn.in_proj_bias).view(len(ids),n,3,4,36).permute(2,0,3,1,4)
        out=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+layer.self_attn.out_proj(out.transpose(1,2).reshape_as(x))
        x=x+layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
    return net.head[0](x)

def save(net,path):
    packed={k:base64.b64encode(v.numpy().astype('<f4').tobytes()).decode() for k,v in net.state_dict().items()}
    (path/'weights.json').write_text(json.dumps(packed,separators=(',',':')))

def main(base,path):
    torch.manual_seed(230)
    rng=random.Random(230)
    assert hashlib.sha256((base/'weights.json').read_bytes()).hexdigest()=='0637eb402f3ad5e0941b1b8d0c9b208f53b6a447269d4a87b188ae61c0072881'
    old,_=load(base)
    rec=[json.loads(line) for line in (path/'index.jsonl').read_text().splitlines()]
    data=np.memmap(path/'corpus.bin',dtype=np.uint16,mode='r')
    print('PPMI',len(rec),len(data),flush=True)
    net,masks=expand(old,path,project(data,rec))
    print('Parameter',sum(w.numel() for w in net.parameters()),flush=True)
    save(net,path)
    train=[]
    long=[]
    for source,label,start,lens in rec:
        parts=[]
        for n in lens:
            parts.append(data[start:start+n])
            start+=n
        if source=='massive':continue
        if len(parts)==1:
            parts=[parts[0][:10],parts[0][10:]]
        for q,a in zip(parts[::2],parts[1::2]):
            if len(a)==0:continue
            # Pick a contiguous window of response tokens, keeping its left context.
            stop=rng.randint(min(12,len(a)),len(a)) if source=='opus' else min(len(a),24)
            seq=[1]+q[-24:].tolist()+[2]+a[max(0,stop-32):stop].tolist()
            train.append(seq[-33:])
            if len(q)+len(a)>=4096 and source=='opus':long.append((q,a))
    rng.shuffle(train)
    print('Windows',len(train),len(long),flush=True)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=0)
    def step(x,targets):
        h=features(net,x)
        logits=net.head[1](h[:,-targets.shape[1]:])
        loss=F.cross_entropy(logits.flatten(0,1),targets.flatten(),ignore_index=0)
        opt.zero_grad()
        loss.backward()
        for k,w in net.named_parameters():
            if k in masks:w.grad[masks[k]]=0
        nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        return loss.item()
    total=0
    for i in range(0,len(train),32):
        batch=train[i:i+32]
        ids=torch.tensor([[0]*(33-len(x))+x for x in batch])
        opt.param_groups[0]['lr']=.0012*(1-.7*i/len(train))
        total+=step(ids[:,:-1],ids[:,-10:])
        if (i//32+1)%50==0:
            print(i//32+1,round(total/50,4),flush=True)
            total=0
    save(net,path)
    for i,(q,a) in enumerate(long[:4]):
        ids=torch.tensor(([1]+q.tolist()+[2]+a.tolist()+[3])[:4096])[None,:]
        print('long',i,round(step(ids[:,:-1],ids[:,-96:]),4),flush=True)
    save(net,path)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
