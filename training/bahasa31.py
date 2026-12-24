"""Train Fadhips' output weights from the previous GGUF. The GGUF needs no external routing."""
from medium30 import *
from eval31 import cases,key
import gguf
from collections import Counter
from itertools import chain
def prompts(wide=False):
    db=dict(line.split('|',1) for line in (root/'data.txt').read_text().splitlines())
    for k in 'ai python token parameter cpu ram loss dataset gpu model chatbot epoch batch tokenizer overfitting gradien transformer attention variabel fungsi list string integer boolean loop bug linux terminal algoritma kode debugging inferensi html css javascript json api git database sql ssd browser'.split():
        a=db['apa itu '+k]
        for s in ['apa itu {}','jelaskan {}','{} itu apa','arti {}','{}','coba jelasin {} dong','apa pengertian {}','tolong bahas {}','saya mau tahu soal {}','maksud {} itu gimana','boleh tahu apa itu {}','aku bingung tentang {}','{} itu apa ya','jelaskan arti {} secara singkat','definisi {}','{} apaan sih','aku ingin belajar {}','kasih penjelasan tentang {}','apa itu {} ya','apa yang dimaksud dengan {}','jelasin {}','{} itu apa sih','apa arti {}','jelaskan {} dong','aku ingin tahu {} itu apa','gimana maksudnya {}','sebenarnya apa itu {}']:
            yield 'konsep',s.format(k),a
        if wide:
            for s in ['aku ingin paham {}','apa maksud {}','jelaskan dong {}','apa sih {}','bahas {} ya','tolong jelaskan apa itu {}','{} artinya apa','pengertian {} itu apa','kalau {} itu gimana','jelasin soal {}','{} maksudnya apa ya','bisa bantu jelaskan {}','jelaskan {} dengan bahasa sederhana','mau tau arti {}','itu apa {}','apa itu {} sih ya','aku kurang paham tentang {}','jelasinnya gimana soal {}']:
                yield 'konsep',s.format(k),a
        for q in ('apa itu '+k.upper(),k.upper()+' itu apa?', 'Jelaskan '+k.upper(),'Apa itu '+k+'?'):
            yield 'konsep',q,a
    if wide:
        for q in ['apa kabar','gimana kabarmu','bagaimana kabarnya','selamat pagi','pagi','terima kasih','makasih','sampai jumpa','siapa kamu','kamu siapa']:
            label={'gimana kabarmu':'apa kabar','bagaimana kabarnya':'apa kabar','pagi':'selamat pagi','makasih':'terima kasih','kamu siapa':'siapa kamu'}.get(q,q)
            for s in ['hei {}','halo {}','{} ya','{} dong','{} fadhips','{} ya kak','{} nih','hai {}','{} banget','{} sudah membantuku','hallo {}','{} teman','{} sekarang','{} hari ini','{} sudah membantu','{} juga']:
                yield 'dialog',s.format(q),db[label]
    for label,qs in [
        ('halo','halo|hai|hei|halo fadhips|halo teman|hallo|hai fadhips|selamat siang|hi|halo kak|hai apa kabar semuanya'),
        ('siapa kamu','siapa kamu|kamu siapa|siapa namamu|namamu siapa|kamu siapa ya|kamu ini siapa|lo siapa|siapa kamu sebenarnya|perkenalkan dirimu|siapa sih kamu|boleh kenalan|kamu itu siapa sih|eh siapa kamu'),
        ('apa kabar','apa kabar|apa kabarmu|gimana kabarnya|hai apa kabar|bagaimana kabarmu|halo bagaimana kabarmu|hallo apa kabar|apa kabar hari ini|kabar kamu gimana|hai fadhips gimana kabarmu'),
        ('terima kasih','terima kasih|makasih|makasih banyak|terima kasih ya|makasih ya|thanks|makasih atas bantuannya|terimakasih sudah bantu|makasih udah bantu aku|terima kasih bantuannya'),
        ('selamat pagi','selamat pagi|pagi|hai pagi|pagi fadhips|pagi kak|halo selamat pagi|selamat pagi semua|selamat pagi fadhips|selamat pagi ya'),
        ('sampai jumpa','sampai jumpa|dadah|selamat tinggal|sampai nanti|aku pergi dulu|bye|sampai ketemu lagi')]:
        for q in qs.split('|'):yield 'dialog',q,db[label]
    for names,a in [
        ('cetak halo di python|python cetak halo|kode python halo|print halo python|python tampilkan halo|tampilkan halo di python|python halo','print("Halo")'),
        ('hello world python|hello world di python|python hello world|program hello world python|cetak hello world di python','print("Hello, world!")'),
        ('fungsi tambah python|fungsi penjumlahan python|fungsi tambah di python|python fungsi tambah|fungsi python untuk menjumlahkan dua angka','def tambah(a, b):\n    return a + b'),
        ('html judul halo|judul halo dengan html|judul halo di html|heading halo html|html h1 halo','<h1>Halo</h1>'),
        ('contoh variabel python|variabel python|contoh variabel di python','umur = 20')]:
        if wide:
            for name in names.split('|'):
                for s in ['tolong {}','{} dong','bantu buat {}','buatkan kode {}','{} sederhana','saya minta {}','gimana bikin {}','contoh kode {}','coba tulis {}']:
                    yield 'kode',s.format(name),a
        for name in names.split('|'):
            for prefix in ['','buat ','buat kode ','bikin ','tuliskan ','contoh ','tolong buatkan ','kasih contoh ','beri saya ','tulisin ','buatkan ','coba buat ']:
                yield 'kode',prefix+name,a
def selected(wide=False):
    seen={key(q) for _,q,_ in cases}
    for group,q,a in prompts(wide):
        h=key(q)
        if h in seen or int(hashlib.sha256(q.lower().encode()).hexdigest(),16)%20==1:continue
        seen.add(h)
        yield group,q,a
@torch.no_grad()
def collect(model,tok):
    saved=model.output
    model.output=nn.Identity()
    records=[];cnt=Counter();yfreq=Counter()
    for group,q,a in selected():
        prefix='Tanya: '+q+'\nJawab:'
        p=[1]+tok.encode(prefix)
        seq=[1]+tok.encode(prefix+' '+a)+[2]
        assert seq[:len(p)]==p
        yfreq[a]+=1
        # Most prompt variance affects the first tokens. Retain full continuations too.
        if yfreq[a]>4 and yfreq[a]%5!=0:seq=seq[:len(p)+2]
        cnt[group]+=1
        records.append((seq,len(p)-1))
    print(cnt)
    records.sort(key=lambda z:len(z[0]))
    xs=[];ys=[];fst=[]
    for i in range(0,len(records),32):
        rows=records[i:i+32]
        x=nn.utils.rnn.pad_sequence([torch.tensor(line[:-1]) for line,_ in rows],batch_first=True)
        out=model(x)
        for f,(line,j) in zip(out,rows):
            xs.append(f[j:len(line)-1]);ys.extend(line[j+1:])
            fst.extend([True]+[False]*(len(line)-j-2))
        if i%320==0:print('features',i,flush=True)
    # Anchor the projection on positions unrelated to the new task.
    anchors=[]
    for line in (root/'data.txt').read_text().splitlines()[200:440]:
        q,a=line.split('|',1)
        if int(hashlib.sha256(q.strip().lower().encode()).hexdigest(),16)%20!=1:
            anchors.extend([1]+tok.encode('Tanya: '+q+'\nJawab: '+a)+[2])
    z=torch.cat([model(t).reshape(-1,D) for t in torch.tensor(anchors[:2048]).view(-1,64).split(8)])
    model.output=saved
    return torch.cat(xs),torch.tensor(ys),torch.tensor(fst),z
def load(path):
    reader=gguf.GGUFReader(path)
    model=Model()
    model.load_state_dict({t.name:torch.tensor(t.data.copy(),dtype=torch.float32) for t in reader.tensors})
    return model
if __name__=='__main__':
    folder=Path(sys.argv[1])
    tok=sp.SentencePieceProcessor(model_file=str(folder/'vocab.model'))
    model=load(sys.argv[2])
    features=collect(model,tok)
    torch.save(features,folder/'features.pt')
