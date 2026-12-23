"""Pelatihan lanjutan dari bobot v1.0 di folder model. BPE tetap."""
from fadhips import *
import json, random, base64, math
from pathlib import Path
import argparse

def load(base):
    weights=json.loads((base/'weights.json').read_text())
    pairs=[tuple(p) for p in json.loads((base/'pairs.json').read_text())]
    bpe=BPE(pairs)
    limit=len(base64.b64decode(weights['position.weight']))//(144*4)
    ff=len(base64.b64decode(weights['blocks.0.linear1.bias']))//4
    model=Fadhips(len(bpe.parts),144,sum(k.endswith('norm1.weight') for k in weights),limit,ff)
    model.load_state_dict({k:torch.frombuffer(bytearray(base64.b64decode(weights[k])),dtype=torch.float32).view_as(v) for k,v in model.state_dict().items()})
    return model,bpe

def read(name):
    return dict(line.split('|',1) for line in (ROOT/name).read_text().splitlines() if line)

def build(bpe):
    rng=random.Random(11)
    base=read('data.txt')
    topics={k[8:]:a for k,a in base.items() if k.startswith('apa itu ')}
    prompts=['apa itu {}','jelasin {}','{} itu apa','maksud {} apa','{}','pengertian {}','apa sih {}','bisa jelaskan {}','apa arti {}','jelaskan {}','arti {} apa','aku mau belajar {}','tolong jelaskan {}','definisi {}','apa maksud {}','bahas {}','tentang {}','{} artinya apa','apa fungsi {}','apa pengertian {}']
    starts=['','','','kak','aku mau tanya','tolong','boleh tanya','coba','halo','permisi','saya mau tahu','hai','maaf','aku ingin tahu','bantu aku']
    ends=['','','','dong','ya','sih','secara singkat','untuk pemula','dalam bahasa sederhana','nih','tolong','itu','kalau bisa']
    blocked=set(read('uji.txt'))|set(read('uji_bebas.txt'))|set(read('uji_baru.txt'))
    assert not blocked.intersection(base)
    rows={}
    def add(q,a):
        q=' '.join(words(q))
        if q in blocked or q in rows:return
        x=[1]+bpe.encode(q)+[2]
        y=bpe.encode(a)+[3]
        if len(x)+len(y)<=64:rows[q]=(x+y[:-1],[0]*(len(x)-1)+y,a)
    for k,v in base.items(): add(k,v)
    n=len(rows)
    for k,a in topics.items():
        for i in range(110):
            p=prompts[i%len(prompts)].format(k)
            if i>=len(prompts):p=rng.choice(starts)+' '+p+' '+rng.choice(ends)
            add(p,a)
    groups={'halo':['halo','hai','hei','hi','halo semua','selamat siang','selamat malam','pagi','hai lagi'], 'siapa kamu':['siapa kamu','kamu siapa','kamu itu siapa','kamu siapa sih','perkenalkan diri kamu','kenalkan dirimu'], 'siapa namamu':['siapa namamu','namamu siapa','nama kamu siapa','siapa nama kamu'], 'apa kabar':['apa kabar','bagaimana kabarmu','gimana kabarmu','gimana kabar kamu','apa kabarmu'], 'terima kasih':['terima kasih','makasih','makasih banyak','terima kasih banyak'], 'cara cetak halo':['cara cetak halo','print halo','tampilkan halo','contoh print halo','cara print halo di python'], 'sampai jumpa':['dadah','sampai jumpa','bye','sampai nanti']}
    for k,questions in groups.items():
        for q in questions:
            for suffix in ['','fadhips','ya','sekarang','teman','hari ini','lagi','dong','kak']:
                add(q+' '+suffix,base[k])
    assert not blocked.intersection(rows)
    print('Dasar',n,'Total',len(rows))
    return list(rows.values()),n

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('awal',type=Path)
    cli.add_argument('--steps',type=int,default=1000)
    args=cli.parse_args()
    torch.manual_seed(110)
    model,bpe=load(args.awal)
    rows,n=build(bpe)
    rng=random.Random(123)
    opt=torch.optim.AdamW(model.parameters(),lr=0.00035)
    for step in range(1,args.steps+1):
        batch=[rows[rng.randrange(n if i<5 else len(rows))] for i in range(18)]
        x,y=[nn.utils.rnn.pad_sequence([torch.tensor(r[j]) for r in batch],batch_first=True) for j in [0,1]]
        opt.param_groups[0]['lr']=.000025+.000325*(1+math.cos(math.pi*step/args.steps))/2
        loss=nn.functional.cross_entropy(model(x).transpose(1,2),y,ignore_index=0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        if step%50==0 or step==args.steps:
            print(step,round(loss.item(),5),flush=True)
        if step%250==0 or step==args.steps:
            packed={k:base64.b64encode(v.numpy().astype('<f4').tobytes()).decode() for k,v in model.state_dict().items()}
            (ROOT.parent/'model/weights.json').write_text(json.dumps(packed,separators=(',',':')))
