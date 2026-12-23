"""Rehearse Indonesian tasks after multilingual training, keeping original coordinates fixed."""
from latih2 import features,save,load,torch,nn,Path,sys,math,random,F
from aksi112 import actions
from latih112 import data112,build,new_data,augment,tambahan_panjang,ROOT
from latih111 import tambahan

def lessons(bpe):
    out=[]
    for line in (ROOT/'opus2.txt').read_text().splitlines():
        ids,k,alias,desc,example=line.split('|')
        a=desc.split('. ')[0].rstrip('.')+'.'
        for word in [k,alias]:
            for prefix in ['apa itu ','jelaskan ','apa arti ','bahas ','jelasin ','kak apa itu ','']:
                x=[1]+bpe.encode(prefix+word)+[2]
                y=bpe.encode(a)+[3]
                out.append((x+y[:-1],[0]*(len(x)-1)+y,a))
    return out

def main(base,path,out):
    torch.manual_seed(232)
    rng=random.Random(232)
    old,_=load(base)
    net,bpe=load(path)
    masks={}
    with torch.no_grad():
        for k,w in net.named_parameters():
            src=old.state_dict()[k]
            if w.shape==src.shape:
                w.requires_grad_(False)
                continue
            masks[k]=tuple(slice(0,i) for i in src.shape)
            if 'linear2.weight' in k:w[:,576:]*=.018
            if k=='head.1.bias':w[1024:]-=3.
    oldrows,n=build(bpe)
    new,k,l=new_data(bpe)
    slang,terms,chats=augment(bpe)
    groups=[oldrows+terms,new[:k]+chats,new[k:k+l]+slang,list(tambahan_panjang(bpe).values())+list(tambahan(bpe).values()),list(data112(bpe).values()),list(actions(bpe).values()),lessons(bpe)]
    groups=[[(torch.tensor(x),torch.tensor(y)) for x,y,_ in group] for group in groups]
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.00022,weight_decay=0.)
    out.mkdir(exist_ok=True)
    (out/'pairs.json').write_bytes((path/'pairs.json').read_bytes())
    total=0
    for i in range(1,401):
        batch=[rng.choice(g) for g,n in zip(groups,[2,2,2,3,2,2,2]) for _ in range(n)]
        x,y=[nn.utils.rnn.pad_sequence(t,batch_first=True) for t in zip(*batch)]
        opt.param_groups[0]['lr']=.00022*(.54+.46*math.cos(math.pi*i/400))
        chosen=y>0
        h=features(net,x)[chosen]
        loss=F.cross_entropy(net.head[1](h),y[chosen])
        opt.zero_grad()
        loss.backward()
        for key,p in net.named_parameters():
            if key in masks:p.grad[masks[key]]=0
        nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        total+=loss.item()
        if i%50==0:
            print(i,round(total/50,5),flush=True)
            total=0
        if i%200==0:save(net,out)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
