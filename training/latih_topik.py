"""Klasifikasi subjek pertanyaan dengan n-gram karakter per kata."""
import torch, re, json, base64, random
from torch import nn
from pathlib import Path
torch.set_num_threads(1)
torch.manual_seed(17)
rng=random.Random(17)
root=Path(__file__).resolve().parent
data=dict(s.split('|',1) for s in (root/'data.txt').read_text().splitlines())
materi={}
for line in (root/'materi.txt').read_text().splitlines():
    key,desc,example=line.split('|')
    materi[key]=[desc,example.replace(r'\n','\n')]
    data['apa itu '+key]=desc
keys=sorted(q[8:] for q in data if q.startswith('apa itu '))
labels={data['apa itu '+k]:i for i,k in enumerate(keys)}

def features(s):
    ids=set()
    for w in re.findall('[a-z0-9]+',s.lower()):
        w='^'+w+'$'
        for j in range(len(w)-2):
            ids.add((ord(w[j])*961+ord(w[j+1])*31+ord(w[j+2]))%2048)
    return list(ids)

train=[(q,labels[a]) for q,a in data.items() if a in labels]
for i,k in enumerate(keys):
    train.append((k,i))
    for _ in range(45):
        before=rng.choice(['jelasin dong','aku pengen ngerti','gimana sih','maksud dari','tolong bahas','saya bingung soal','berikan definisi','definisi','ceritakan','sederhananya','apakah','kasih penjelasan','sebenarnya','pengertian dari','penjelasan singkat',''])
        after=rng.choice(['itu maksudnya apa','itu bagaimana','di komputer','itu untuk apa','itu artinya apa','dalam bahasa sederhana','untuk pemula','secara sederhana','dalam pemrograman','itu gimana','apa artinya'])
        train.append((' '.join([before,k,after]).strip(),i))
train=sorted(set(train))
x=torch.zeros(len(train),2048)
for j,(q,i) in enumerate(train):
    x[j,features(q)]=1
y=torch.tensor([i for q,i in train])
net=nn.Sequential(nn.Linear(2048,96),nn.ReLU(),nn.Linear(96,len(keys)))
opt=torch.optim.AdamW(net.parameters(),lr=.008)
for epoch in range(20):
    for ids in torch.randperm(len(x)).split(96):
        loss=nn.functional.cross_entropy(net(x[ids]),y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
print(len(keys),len(train),sum(p.numel() for p in net.parameters()),int((net(x).argmax(1)==y).sum()))
for file in ('uji.txt','uji_bebas.txt'):
    assert not set(q for q,_ in train)&{l.split('|')[0] for l in (root/file).read_text().splitlines()}
def pack(p):
    return base64.b64encode(p.detach().numpy().astype('<f4').tobytes()).decode()
(root.parent/'model/topik.json').write_text(json.dumps([keys,*map(pack,net.parameters())]))

(root.parent/'model/materi.json').write_text(json.dumps(materi,ensure_ascii=False,indent=2))
