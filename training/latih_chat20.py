"""Latihan lanjutan Fadhips dari salinan model/ rilis 1.9."""
import argparse,base64,hashlib,json,math,random
from pathlib import Path
import torch
from torch import nn
from lanjut import load,build,read,ROOT
from fadhips import words

def new_data(bpe):
    rng=random.Random(2020)
    held=set().union(*(read(x+'.txt') for x in ('uji','uji_baru','uji_bebas','evaluasi20')))
    base=read('data.txt')
    rows={}
    def put(q,a):
        q=' '.join(words(q))
        if q in held or q in base or q in rows:return
        prefix=[1]+bpe.encode(q)+[2]
        target=bpe.encode(a)+[3]
        if len(prefix)+len(target)<=64:
            rows[q]=(prefix+target[:-1],[0]*(len(prefix)-1)+target,a)
    for line in (ROOT/'chat20.txt').read_text().splitlines():
        origin,a,*questions=line.split('|')
        count=len(rows)
        for q in questions:
            put(q,a)
            for i in range(15):
                start=rng.choice(['','','','kak','hai','hallo','halo','tolong','eh','boleh tanya','aku mau tanya'])
                end=rng.choice(['','','','ya','dong','nih','kak','sih','bro','fadhips','deh'])
                put(f'{start} {q} {end}',a)
        if len(rows)==count:raise ValueError(a)
    n=len(rows)
    for k,a in read('gaul20.txt').items():
        for pattern in ['apa arti {}','{} artinya apa','apa maksud {}','arti {}','{} itu apa','singkatan {}','arti {} apa','{} maksudnya apa','apa kepanjangan {}','arti {} dong']:
            put(pattern.format(k),'Artinya '+a+'.')
    slang=len(rows)-n
    for k,a in base.items():
        if not k.startswith('apa itu '):continue
        for p in ['gmn cara memahami {}','mksd {} ap','jelasin {} dgn singkat','apa itu {} dlm komputer','apa arti {} dlm bhs sederhana','apa tuh {}','{} apaan','bisa jelasin {} gk','kmu tahu apa itu {}','{} itu ap','arti {} apa ya kak','hallo apa itu {}']:
            put(p.format(k[8:]),a)
    print('Dialog',n,'Gaul',slang,'Topik',len(rows)-n-slang,'Total baru',len(rows),flush=True)
    assert not held.intersection(rows)
    return list(rows.values()),n,slang

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    assert hashlib.sha256((args.base/'weights.json').read_bytes()).hexdigest()=='fb2a13bc7e4ff1e76f5bb24626684b6d0f22236699c0dc0086a720bfe84125e6'
    args.out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(220)
    model,bpe=load(args.base)
    rng=random.Random(219)
    old,n=build(bpe)
    new,k,l=new_data(bpe)
    print('Bobot',sum(p.numel() for p in model.parameters()),flush=True)
    groups=[old[:n],old,new[:k],new[k:k+l],new[k+l:]]
    groups=[[(torch.tensor(x),torch.tensor(y)) for x,y,_ in group] for group in groups]
    opt=torch.optim.AdamW(model.parameters(),lr=.00032)
    losses=[]
    for step in range(1,1201):
        batch=[rng.choice(group) for group,size in zip(groups,[2,4,6,3,1]) for _ in range(size)]
        x,y=[nn.utils.rnn.pad_sequence(t,batch_first=True) for t in zip(*batch)]
        opt.param_groups[0]['lr']=.00002+.00030*(1+math.cos(math.pi*step/1200))/2
        pred=model(x)
        loss=nn.functional.cross_entropy(pred.transpose(1,2),y,ignore_index=0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        losses.append(loss.item())
        if step%100==0:
            print(step,round(sum(losses)/len(losses),6),flush=True)
            losses=[]
        if step%400==0:
            file=args.out/str(step)
            file.mkdir(exist_ok=True)
            packed={k:base64.b64encode(v.numpy().astype('<f4').tobytes()).decode() for k,v in model.state_dict().items()}
            (file/'weights.json').write_text(json.dumps(packed,separators=(',',':')))
            (file/'pairs.json').write_bytes((args.base/'pairs.json').read_bytes())
if __name__=='__main__':main()
