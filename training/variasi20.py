"""Putaran kedua untuk variasi kalimat. Jalankan setelah latih_chat20.py."""
import argparse,random,json,math,base64
from pathlib import Path
from lanjut import build,load,read,ROOT
from latih_chat20 import new_data
from fadhips import torch,nn,words

def extra_pairs():
    data=read('data.txt')
    terms={q[8:]:a for q,a in data.items() if q.startswith('apa itu ')}
    gaul=read('gaul20.txt')
    blocked=set().union(*(read(k+'.txt') for k in ('uji','uji_baru','uji_bebas','evaluasi20')))
    for k in gaul:
        blocked.update(['kak apa arti '+k+' sih','permisi '+k+' itu maksudnya apa ya'])
    groups=[{}, {}, {}]
    rng=random.Random(137)
    def add(group,q,a):
        q=' '.join(words(q))
        if q not in blocked and q not in data:groups[group][q]=a
    starts=['','tolong','hai','kak','maaf','bisa jelasin','mau tahu','halo','eh','kalau','boleh tanya','coba','aku penasaran','aku ingin paham','bro','bantu jelaskan','sebenarnya']
    ends=['','dong','ya','kak','nih','sih','itu','bro','deh','tolong','secara singkat','dengan sederhana','buat aku','sekarang']
    for k,v in gaul.items():
        for i in range(90):
            pattern=rng.choice(['arti {}','apa maksud {}','apa arti {}','{} artinya apa','{} itu apa','{} maksudnya apa','singkatan {}','makna {}','apa kepanjangan {}','{} berarti apa'])
            add(0,rng.choice(starts)+' '+pattern.format(k)+' '+rng.choice(ends),'Artinya '+v+'.')
    for k,a in terms.items():
        for i in range(65):
            pattern=rng.choice(['{}','{} digunakan untuk apa','{} itu apa','jelaskan {}','apa arti {}','apa fungsi {}','apa sih {}','istilah {}','pengertian {}','soal {}','tentang {}','definisi {}','apa maksud dari {}','maksud {} itu apa'])
            add(1,rng.choice(starts)+' '+pattern.format(k)+' '+rng.choice(ends),a)
    for line in (ROOT/'chat20.txt').read_text().splitlines():
        _,a,*questions=line.split('|')
        for q in questions:
            for i in range(14):
                add(2,rng.choice(['eh','kak','tolong','aku','hai','halo','boleh',''])+' '+q+' '+rng.choice(ends),a)
    return groups

def augment(bpe):
    groups=[]
    for data in extra_pairs():
        samples=[]
        for q,a in data.items():
            x=[1]+bpe.encode(q)+[2]
            y=bpe.encode(a)+[3]
            if len(x)+len(y)<=64:samples.append((x+y[:-1],[0]*(len(x)-1)+y,a))
        groups.append(samples)
    print('Tambahan tahap kedua',list(map(len,groups)),flush=True)
    return groups

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('base',type=Path)
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    torch.manual_seed(191)
    model,bpe=load(args.base)
    old,n=build(bpe)
    new,k,l=new_data(bpe)
    groups=[old,new[:k],new[k:k+l],*augment(bpe)]
    groups=[[(torch.tensor(x),torch.tensor(y)) for x,y,_ in group] for group in groups]
    rng=random.Random(192)
    opt=torch.optim.AdamW(model.parameters(),lr=.00016)
    losses=[]
    for step in range(1,801):
        batch=[rng.choice(g) for g,size in zip(groups,[4,2,1,4,3,2]) for _ in range(size)]
        x,y=[nn.utils.rnn.pad_sequence(t,batch_first=True) for t in zip(*batch)]
        opt.param_groups[0]['lr']=.000015+.000145*(1+math.cos(math.pi*step/800))/2
        loss=nn.functional.cross_entropy(model(x).transpose(1,2),y,ignore_index=0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        losses.append(loss.item())
        if step%100==0:
            print(step,round(sum(losses)/len(losses),6),flush=True)
            losses=[]
    args.out.mkdir(exist_ok=True,parents=True)
    packed={k:base64.b64encode(v.numpy().astype('<f4').tobytes()).decode() for k,v in model.state_dict().items()}
    (args.out/'weights.json').write_text(json.dumps(packed,separators=(',',':')))
    (args.out/'pairs.json').write_bytes((args.base/'pairs.json').read_bytes())
