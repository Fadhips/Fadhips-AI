"""Latih variasi posisi istilah dan panjang pertanyaan dari checkpoint 1500."""
from latih111 import load,build,ROOT,new_data,augment,torch,nn,random,math,base64,json,sys,Path

def tambahan_panjang(bpe):
    rng=random.Random(112)
    data=json.loads((ROOT.parent/'model/materi.json').read_text())
    rows={}
    for k,(a,_) in data.items():
        a=a.split('. ')[0].rstrip('.')+'.'
        for i in range(165):
            start=rng.choice(['','mohon','halo','permisi','mau tahu','hai kak','tolong','aku penasaran','kak','eh','saya ingin tahu','bisa bantu','aku belum paham','aku ingin belajar'])
            prompt=rng.choice(['{}','arti {}','apa itu {}','{} itu apa','maksud dari {}','apa arti {}','terangkan {}','jelaskan {}','bisa jelasin {}','pengertian {}','apa sih {}','jelaskan tentang {}','apa fungsi {}','bahas {}','istilah {}'])
            end=rng.choice(['','','','dong','ya','kak','secara singkat','untuk pemula','sih','itu apa ya','dengan sederhana','dalam bahasa sederhana','dong kak','buat pemula','sekarang'])
            q=' '.join((start+' '+prompt.format(k)+' '+end).split())
            x=[1]+bpe.encode(q)+[2]
            y=bpe.encode(a)+[3]
            if len(x)+len(y)<=64:rows[q]=(x+y[:-1],[0]*(len(x)-1)+y,a)
    return rows

def main(base,out):
    torch.manual_seed(112)
    model,bpe=load(base)
    assert len(model.blocks)==5
    old,n=build(bpe)
    new,k,l=new_data(bpe)
    slang,terms,chats=augment(bpe)
    extra=tambahan_panjang(bpe)
    print('Variasi',len(extra),flush=True)
    groups=[old+terms,new[:k]+chats,new[k:k+l]+slang,list(extra.values())]
    groups=[[(torch.tensor(x),torch.tensor(y)) for x,y,_ in group] for group in groups]
    opt=torch.optim.AdamW(model.parameters())
    rng=random.Random(112)
    total=0
    for step in range(1,801):
        batch=[rng.choice(g) for g,count in zip(groups,[3,5,2,6]) for _ in range(count)]
        x,y=[nn.utils.rnn.pad_sequence(t,batch_first=True) for t in zip(*batch)]
        opt.param_groups[0]['lr']=.00018*(.55+.45*math.cos(math.pi*step/800))
        loss=nn.functional.cross_entropy(model(x).transpose(1,2),y,ignore_index=0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        total+=loss.item()
        if step%100==0:
            print(step,round(total/100,6),flush=True)
            total=0
    out.mkdir(parents=True,exist_ok=True)
    packed={k:base64.b64encode(v.numpy().astype('<f4').tobytes()).decode() for k,v in model.state_dict().items()}
    (out/'weights.json').write_text(json.dumps(packed,separators=(',',':')))
    (out/'pairs.json').write_bytes((base/'pairs.json').read_bytes())

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
