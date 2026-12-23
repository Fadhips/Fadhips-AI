"""2.2: rehearse previous tasks alongside two-turn Indonesian conversations."""
from selaras2 import *
import json
def main(base,path,out,phase=None):
    torch.manual_seed(322)
    rng=random.Random(322)
    old,legacy=load(base)
    net,bpe=load(path)
    oldrows,n=build(bpe)
    new,k,l=new_data(bpe)
    slang,terms,chats=augment(bpe)
    groups=[oldrows+terms,new[:k]+chats,new[k:k+l]+slang,list(tambahan_panjang(bpe).values())+list(tambahan(bpe).values()),list(data112(bpe).values()),list(actions(bpe).values()),lessons(bpe)]
    follow=[]
    material=json.loads((ROOT.parent/'model/materi.json').read_text())
    for line in (ROOT/'opus2.txt').read_text().splitlines():
        _,key,alias,desc,example=line.split('|')
        material[key]=material[alias]=(desc,example)
    for key,(desc,example) in material.items():
        for start in ['apa itu ', 'jelaskan ', 'aku belajar ', 'bahas ']:
            for question in ['contohnya?', 'kasih contoh', 'contoh dong', 'apa artinya?', 'maksudnya?', 'jelaskan lagi']:
                a=example if 'contoh' in question else desc.split('. ')[0].rstrip('.')+'.'
                follow.append(([1]+bpe.encode(start+key+'\n'+question)+[2],[],a))
    groups.append(follow)
    print('Training groups',list(map(len,groups)),flush=True)
    if phase:
        html='<!doctype html>\n<html lang="id">\n<title>Halo</title>\n<h1>Halo, dunia!</h1>\n</html>'
        groups.append([([1]+bpe.encode(v+' '+k+' '+e)+[2],[],html)
            for v in ['buat','buatkan','kasih','contoh','bikin','tolong buatkan','tulis']
            for k in ['kode html','halaman html','html','website']
            for e in ['sederhana','dasar','simpel','hello world','untuk pemula']])
        groups[7]=[row for row in follow if 'contoh' in bpe.decode(row[0][1:-1])]
    def pair(x,y,a):
        pre=x[:x.index(2)+1]
        target=legacy.encode(a)+[3]
        return torch.tensor(pre+target[:-1]),torch.tensor([0]*(len(pre)-1)+target)
    groups=[[pair(*item) for item in group] for group in groups]
    opt=torch.optim.AdamW(net.parameters(),lr=.00015,weight_decay=0.)
    out.mkdir(exist_ok=True)
    (out/'pairs.json').write_bytes((path/'pairs.json').read_bytes())
    total=0
    # For rehearsal the target vocabulary is the old byte-complete subset.
    steps=320 if phase else 800
    counts=[1,2,1,3,2,1,0,6,1] if phase else [2,3,1,5,2,1,1,2]
    for i in range(1,steps+1):
        batch=[rng.choice(g) for g,n in zip(groups,counts) for _ in range(n)]
        x,y=[nn.utils.rnn.pad_sequence(t,batch_first=True) for t in zip(*batch)]
        opt.param_groups[0]['lr']=(.00013 if phase else .000115)*(.55+.45*math.cos(math.pi*i/steps))
        chosen=y>0
        h=features(net,x)[chosen]
        outlayer=net.head[1]
        loss=F.cross_entropy(F.linear(h,outlayer.weight[:1024],outlayer.bias[:1024]),y[chosen])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        total+=loss.item()
        if i%50==0 or i==steps:
            print(i,round(total/((i-1)%50+1),5),flush=True)
            total=0
        if i in (400,steps):
            dest=out/str(i)
            dest.mkdir(exist_ok=True)
            (dest/'pairs.json').write_bytes((out/'pairs.json').read_bytes())
            save(net,dest)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
