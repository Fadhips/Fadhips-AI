"""Perbesar Transformer 1.10 dan latih topik tambahan pada CPU."""
from lanjut import load,build,ROOT
from latih_chat20 import new_data
from variasi20 import augment
from fadhips import torch,nn
from pathlib import Path
import random,math,base64,json,sys,copy,hashlib

def tambahan(bpe):
    data=json.loads((ROOT.parent/'model/materi.json').read_text())
    samples={}
    for k,(desc,_) in data.items():
        a=desc.split('.')[0]+'.' if '. ' in desc else desc
        for p in ('{}','apa itu {}','{} itu apa','apa arti {}','jelaskan {}','arti {}','definisi {}','{} apaan','pengertian {}','apa fungsi {}','apa maksud {}','jelasin {}','belajar {}','tentang {}','{} artinya apa','bahas {}'):
            for start,end in [('', ''),('kak ',' dong'),('tolong ',' ya'),('halo ',' sih'),('',' untuk pemula')]:
                q=start+p.format(k)+end
                x=[1]+bpe.encode(q)+[2]
                y=bpe.encode(a)+[3]
                if len(x)+len(y)<=64:samples[q]=(x+y[:-1],[0]*(len(x)-1)+y,a)
    return samples

def main(base,out):
    assert hashlib.sha256((base/'weights.json').read_bytes()).hexdigest()=='4687d7640594596b905b87c4f77fb88556b6df117783f2f77e5b9dffa5e25c37'
    torch.manual_seed(111)
    model,bpe=load(base)
    for i in range(2):
        layer=copy.deepcopy(model.blocks[i+1])
        for m in [layer.linear2,layer.self_attn.out_proj]:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        model.blocks.append(layer)
    print('Parameter',sum(p.numel() for p in model.parameters()),flush=True)
    old,n=build(bpe)
    new,k,l=new_data(bpe)
    slang,terms,chats=augment(bpe)
    extra=tambahan(bpe)
    print('Tambahan',len(extra),'topik',len(set(a for x,y,a in extra.values())),flush=True)
    groups=[old[:n]+old+terms,new[:k]+chats,new[k:k+l]+slang,list(extra.values())]
    groups=[[(torch.tensor(x),torch.tensor(y)) for x,y,_ in group] for group in groups]
    opt=torch.optim.AdamW([{'params':model.blocks[3:].parameters()},{'params':list(model.blocks[:3].parameters())+list(model.head.parameters())+list(model.token.parameters())+list(model.position.parameters())}])
    rng=random.Random(111)
    total=0
    for step in range(1,1501):
        batch=[rng.choice(g) for g,count in zip(groups,[4,3,2,7]) for _ in range(count)]
        x,y=[nn.utils.rnn.pad_sequence(t,batch_first=True) for t in zip(*batch)]
        for group,lr in zip(opt.param_groups,[.001,.00018]):
            group['lr']=lr*(.55+.45*math.cos(math.pi*step/1500))
        loss=nn.functional.cross_entropy(model(x).transpose(1,2),y,ignore_index=0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        total+=loss.item()
        if step%100==0:
            print(step,round(total/100,6),flush=True)
            total=0
        if step%500==0:
            folder=out/str(step)
            folder.mkdir(parents=True,exist_ok=True)
            packed={k:base64.b64encode(v.numpy().astype('<f4').tobytes()).decode() for k,v in model.state_dict().items()}
            (folder/'weights.json').write_text(json.dumps(packed,separators=(',',':')))
            (folder/'pairs.json').write_bytes((base/'pairs.json').read_bytes())

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
