"""Small Llama architecture trained from random initialization on CPU."""
import json,sys,math,random,time,hashlib,os
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import sentencepiece as sp
root=Path(__file__).resolve().parent
D,V,L,H,M,C=384,16384,8,6,1024,8192
torch.set_num_threads(2)
class Block(nn.Module):
 def __init__(self):
    super().__init__()
    self.attn_norm=nn.RMSNorm(D,eps=1e-5)
    self.ffn_norm=nn.RMSNorm(D,eps=1e-5)
    for k in ('attn_q','attn_k','attn_v','attn_output'):setattr(self,k,nn.Linear(D,D,bias=False))
    self.ffn_gate=nn.Linear(D,M,bias=False)
    self.ffn_up=nn.Linear(D,M,bias=False)
    self.ffn_down=nn.Linear(M,D,bias=False)
 def forward(self,x,c,s):
    b,t,_=x.shape
    z=self.attn_norm(x)
    def heads(w):return w(z).view(b,t,H,64).transpose(1,2)
    def rope(w):
        a,b=w[...,::2],w[...,1::2]
        return torch.stack([a*c-b*s,a*s+b*c],-1).flatten(-2)
    v=F.scaled_dot_product_attention(rope(heads(self.attn_q)),rope(heads(self.attn_k)),heads(self.attn_v),is_causal=True)
    x=x+self.attn_output(v.transpose(1,2).reshape(b,t,D))
    y=self.ffn_norm(x)
    return x+self.ffn_down(F.silu(self.ffn_gate(y))*self.ffn_up(y))
class Model(nn.Module):
 def __init__(self):
    super().__init__()
    self.token_embd=nn.Embedding(V,D)
    self.blk=nn.ModuleList(Block() for _ in range(L))
    self.output_norm=nn.RMSNorm(D,eps=1e-5)
    self.output=nn.Linear(D,V,bias=False)
    for n,p in self.named_parameters():
        if p.ndim==2:nn.init.normal_(p,std=.01 if 'down' in n or 'attn_output' in n else .023)
 def forward(self,x,indices=None):
    assert x.size(1)<=C
    a=torch.outer(torch.arange(x.size(1)),10000**(-torch.arange(0,64,2)/64))
    c,s=a.cos(),a.sin()
    x=self.token_embd(x)
    for layer in self.blk:x=layer(x,c,s)
    return self.output(self.output_norm(x if indices is None else x[:,indices]))
def rows(aya):
 from kode27 import pairs
 for line in (root/'data.txt').read_text().splitlines():
    q,a=line.split('|',1)
    yield 'dasar',q,a
 for line in (root/'materi.txt').read_text().splitlines():
    k,d,e=line.split('|')
    yield 'materi','apa itu '+k,d
    yield 'materi','contoh '+k,e
 for line in (root/'chat20.txt').read_text().splitlines():
    _,a,*qs=line.split('|')
    for q in qs:yield 'dialog',q,a
 for k,a in pairs():
    yield 'kode','buat kode '+' '.join(k),a
 for q,a in json.load(aya.open()):
    if len(q)+len(a)<700 and '@' not in q+a and 'http' not in q+a:yield 'aya',q,a
def train(folder,tasks,aya,steps,resume=None):
 from collections import Counter
 data=list(rows(aya))
 torch.manual_seed(301)
 seed=int(os.environ.get('FADHIPS_SEED','301'))
 print('shuffle seed',seed)
 rng=random.Random(seed)
 if not resume:
    def corpus():
        for _,q,a in data:yield q+' '+a
        for line in tasks.open():
            src,_,q=json.loads(line)
            if src in ('intisari','MASSIVE','CodeAlpaca','Aya','tegar','dialog'):yield q
    sp.SentencePieceTrainer.train(sentence_iterator=corpus(),model_prefix=str(folder/'vocab'),vocab_size=V,model_type='bpe',byte_fallback=True,normalization_rule_name='identity',remove_extra_whitespaces=False,num_threads=2,shuffle_input_sentence=False,minloglevel=2)
 tok=sp.SentencePieceProcessor(model_file=str(folder/'vocab.model'))
 model=Model()
 if resume and str(resume).endswith('.gguf'):
    import gguf
    reader=gguf.GGUFReader(resume)
    model.load_state_dict({t.name:torch.tensor(t.data.copy(),dtype=torch.float32) for t in reader.tensors})
 elif resume:model.load_state_dict(torch.load(resume,map_location='cpu',weights_only=True))
 print('parameters',sum(p.numel() for p in model.parameters()))
 train=[];test=[];seen=set();cnt=Counter()
 for src,q,a in data:
    key=q.strip().lower()
    if key in seen:continue
    seen.add(key)
    val=int(hashlib.sha256(key.encode()).hexdigest(),16)%20==1
    line=[1]+tok.encode('Tanya: '+q+'\nJawab: '+a)+[2]
    if len(line)>192:continue
    cnt[src,val]+=1
    (test if val else train).append(line)
 print(cnt,'training tokens',sum(map(len,train)))
 def pack(rows):
    p=sum(rows,[])
    return torch.tensor(p[:(len(p)//64)*64]).view(-1,64)
 ev=pack(test)[:10]
 @torch.no_grad()
 def evaluate():
    return F.cross_entropy(model(ev[:,:-1]).flatten(0,1),ev[:,1:].flatten()).item()
 optimizer=torch.optim.AdamW(model.parameters(),lr=.0007,fused=True)
 print('validation initial',evaluate())
 start=time.time()
 for step in range(steps):
    if step==0 or i+6>len(batch):
        rng.shuffle(train);batch=pack(train);i=0
    x=batch[i:i+6];i+=6
    lr=(.00025 if resume else .0008)*min(1,(step+1)/30)*(.15+.85*(1+math.cos(math.pi*step/(steps if resume else max(steps,1100))))/2)
    optimizer.param_groups[0]['lr']=lr
    optimizer.zero_grad(set_to_none=True)
    loss=F.cross_entropy(model(x[:,:-1]).flatten(0,1),x[:,1:].flatten())
    if not torch.isfinite(loss):raise ValueError('Loss non-finite')
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    if step in (0,9) or (step+1)%100==0 or step==steps-1:
        print(step+1,round(loss.item(),4),round(evaluate(),4),round(time.time()-start,2))
        if step>=99 or step==steps-1:
            torch.save(model.state_dict(),folder/'next.pt')
            (folder/'next.pt').replace(folder/'model.pt')
if __name__=='__main__':train(*map(Path,sys.argv[1:4]),int(sys.argv[4]),*sys.argv[5:])
