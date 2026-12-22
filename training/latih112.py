"""Adaptasi manual UltraTerminal, dengan verifikasi terhadap katalog asli."""
import hashlib
from variasi111 import tambahan_panjang
from latih111 import load,build,ROOT,new_data,augment,torch,nn,random,math,base64,json,sys,Path

def materi():
    return [line.split('|') for line in (ROOT/'ultra112.txt').read_text().splitlines()]

def data112(bpe):
    rows={}
    for uid,k,a in materi():
        count=len(rows)
        for p in ['{}','apa itu {}','arti {}','apa arti {}','jelasin {}','{} itu apa','definisi {}','bahas {}','jelaskan {}','apa fungsi {}','pengertian {}','maksud {} apa','apa maksud {}','{} apaan','{} artinya apa','terangkan {}']:
            for start,end in [('',''),('kak ',' dong'),('hai ',' ya'),('bisa ',' dong'),('tolong ',''),('',' sih'),('aku mau tahu ',' nih'),('halo ',' kak')]:
                q=start+p.format(k)+end
                x=[1]+bpe.encode(q)+[2]
                y=bpe.encode(a)+[3]
                if len(x)+len(y)<=64:rows[q]=(x+y[:-1],[0]*(len(x)-1)+y,a)
        assert len(rows)>count,k
    return rows

def main(base,catalog,out):
    assert hashlib.sha256((base/'weights.json').read_bytes()).hexdigest()=='1a662df72185e1ffefba17ba85f4f7e8295ece36c3e6a1ac2cfa2d47c29ee145'
    assert hashlib.sha256(catalog.read_bytes()).hexdigest()=='60884fa5481c8a5d37fa6ba0b4bc5bc10e984abb1536ebeb1486c8abb99b9dfe'
    records={r['task_id']:r for r in map(json.loads,catalog.read_text().splitlines())}
    ids={uid for uid,k,a in materi()}
    for uid in ids:
        r=records[uid]
        assert r['training_admissible'] is True and r['source_license']=='Apache-2.0'
        assert json.loads(r['source_record_json'])['split']=='train'
    torch.manual_seed(1120)
    model,bpe=load(base)
    rows=data112(bpe)
    print('Tugas',len(ids),'Konsep',len(materi()),'Prompt baru',len(rows),flush=True)
    old,n=build(bpe)
    new,k,l=new_data(bpe)
    slang,terms,chats=augment(bpe)
    groups=[old+terms,new[:k]+chats,new[k:k+l]+slang,list(tambahan_panjang(bpe).values()),list(rows.values())]
    groups=[[(torch.tensor(x),torch.tensor(y)) for x,y,_ in group] for group in groups]
    opt=torch.optim.AdamW(model.parameters())
    rng=random.Random(1120)
    total=0
    for step in range(1,801):
        batch=[rng.choice(g) for g,count in zip(groups,[3,2,2,3,6]) for _ in range(count)]
        x,y=[nn.utils.rnn.pad_sequence(t,batch_first=True) for t in zip(*batch)]
        opt.param_groups[0]['lr']=.00017*(.55+.45*math.cos(math.pi*step/800))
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
