"""Lanjutan terawasi untuk memilih aksi terbatas dari prompt tanpa argumen."""
from latih112 import data112,load,build,ROOT,new_data,augment,tambahan_panjang,torch,nn,random,math,base64,json,sys,Path

def plans():
    return [line.split('|') for line in (ROOT/'aksi112.txt').read_text().splitlines()]

def actions(bpe):
    rows={}
    for label,cmd,*phrases in plans():
        for phrase in phrases:
            for prefix in ['jalankan ','terminal ','eksekusi ','tolong jalankan ','coba jalankan ','run ','jalankan python ','jalankan di terminal ','buat dan jalankan ','tes di terminal ','tolong eksekusi ']:
                for end in ['',' dong',' ya',' di terminal']:
                    q=prefix+phrase+end
                    x=[1]+bpe.encode(q)+[2]
                    y=bpe.encode(cmd)+[3]
                    if len(x)+len(y)<=64:rows[q]=(x+y[:-1],[0]*(len(x)-1)+y,cmd)
    return rows

def main(base,out):
    torch.manual_seed(1212)
    model,bpe=load(base)
    old,n=build(bpe)
    new,k,l=new_data(bpe)
    slang,terms,chats=augment(bpe)
    act=actions(bpe)
    print('Prompt aksi',len(act),flush=True)
    groups=[old+terms,new[:k]+chats,new[k:k+l]+slang,list(tambahan_panjang(bpe).values()),list(data112(bpe).values()),list(act.values())]
    groups=[[(torch.tensor(x),torch.tensor(y)) for x,y,_ in group] for group in groups]
    opt=torch.optim.AdamW(model.parameters())
    rng=random.Random(1212)
    total=0
    for step in range(1,501):
        batch=[rng.choice(g) for g,count in zip(groups,[3,2,1,2,2,6]) for _ in range(count)]
        x,y=[nn.utils.rnn.pad_sequence(t,batch_first=True) for t in zip(*batch)]
        opt.param_groups[0]['lr']=.00016*(.55+.45*math.cos(math.pi*step/500))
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
