"""One fixed update to the output projection, with regression protection."""
import re
from bahasa31 import *
import holdout31
from panel32 import names,args
folder=Path(sys.argv[1])
seed=int(os.environ['FADHIPS_SEED'])
rng=random.Random(seed)
torch.manual_seed(seed)
model=load(folder/'base.gguf')
tok=sp.SentencePieceProcessor(model_file=str(folder/'vocab.model'))
projection=model.output
model.output=nn.Identity()
approved=json.load((folder/'approved.json').open())
ops=['a + b','a - b','a * b','s.upper()','sorted(x)','sum(x)','[n for n in x if n % 2 == 0]']
desc=['penjumlahan|menjumlahkan dua angka|tambah dua bilangan','pengurangan|mengurangi dua angka|kurang dua bilangan','perkalian|mengalikan dua angka|kali dua bilangan','huruf besar|mengubah teks ke huruf besar|uppercase','mengurutkan list|urutkan daftar angka|sort list','jumlah isi list|menjumlahkan elemen list|total angka dalam list','filter angka genap|bilangan genap dari list|cari angka genap']
def groups():
    for i,name in enumerate(names):
        sig=['a, b']*3+['s','x','x','x']
        answer=f'def {name}({sig[i]}):\n    return {ops[i]}'
        for q in approved.get(name,[]):yield 'CodeAlpaca' if i==0 else 'MBPP',q,answer
        stems=['fungsi '+name+' python','fungsi '+name+' di python','fungsi python '+name,'python fungsi '+name,'fungsi '+name+' dengan python','fungsi '+name+' pakai python','kode python fungsi '+name]
        for stem in stems:
            for prefix in ['','buat ','buatkan ','tolong buat ','bikin ','coba buat ','berikan ','kasih contoh ','tulis ','aku mau ','minta ','contoh ','tolong bikin ','tuliskan ','bikinin ','saya perlu ']:
                yield 'program lokal',prefix+stem,answer
        for alt in desc[i].split('|'):
            for fmt in ['fungsi python {}','buat fungsi python untuk {}','bikin kode python {}','buat fungsi {} dengan python','tolong buat fungsi {} python','contoh fungsi python {}','fungsi {} di python','tulis fungsi untuk {} pakai python']:
                yield 'adaptasi lokal',fmt.format(alt),answer
        for p in ('buat fungsi '+name+' python','fungsi '+name+' di python','bikin fungsi python '+name,'tolong buatkan fungsi '+name+' python','contoh fungsi '+name+' python','buat fungsi '+name+' dengan python'):
            for q in ('contohnya','cara pakainya','contoh penggunaan','contoh pakai','cara memanggilnya','contoh pemanggilan','tunjukkan cara pakainya','bagaimana cara memakainya','coba kasih contoh','beri contoh pemakaiannya','contoh panggil fungsi tadi','contoh penggunaannya dong'):
                yield 'dua giliran',p+'\nJawab: '+answer+'\nTanya: '+q,'print('+name+args[i]+')'
def records():
    denied={key(q) for _,q,_ in cases+holdout31.cases}
    seen=set()
    for source,items in [('baru',groups()),('ulang',selected(True))]:
        for g,q,a in items:
            k=key(q)
            if k in denied or k in seen or re.search(r'@|https?://|\d{7}|password|api key',q,re.I):continue
            seen.add(k)
            yield g if source=='baru' else 'ulang '+g,q,a
@torch.no_grad()
def features():
    rows=[];counts=Counter()
    for g,q,a in records():
        prompt='Tanya: '+q+'\nJawab:'
        p=[1]+tok.encode(prompt)
        seq=[1]+tok.encode(prompt+' '+a)+[2]
        assert seq[:len(p)]==p
        rows.append((seq,len(p)-1,g.startswith('ulang')))
        counts[g]+=1
    print('seed',seed,counts)
    rows.sort(key=lambda x:len(x[0]))
    X=[];Y=[];old=[];anchor=[]
    for i in range(0,len(rows),32):
        part=rows[i:i+32]
        h=model(nn.utils.rnn.pad_sequence([torch.tensor(q[:-1]) for q,j,b in part],batch_first=True))
        for z,(q,j,b) in zip(h,part):
            X.append(z[j:len(q)-1]);Y.extend(q[j+1:]);old.extend([b]*(len(q)-j-1))
            anchor.append(z[rng.randrange(j)])
        if i%640==0: print('features',i)
    return torch.cat(X),torch.tensor(Y),torch.tensor(old),torch.stack(anchor)
@torch.no_grad()
def fit(X,y,old,Z):
    W=projection.weight
    classes,idx=y.unique(return_inverse=True)
    base=X@W[classes].T
    other=[]
    for part in X.split(384):
        scores=part@W.T
        scores[:,classes]=-1e9
        other.append(scores.amax(1))
    other=torch.cat(other)
    print('positions, dim, outputs',X.shape,classes.numel())
    # Preserve earlier predictions. Learn only where the new targets lack margin.
    P=torch.linalg.solve((X.T@X+.4*Z.T@Z+4*torch.eye(D)).double(),X.T.double()).float()
    delta=torch.zeros_like(W[classes].T)
    ids=torch.arange(len(y))
    for i in range(81):
        scores=base+X@delta
        correct=scores[ids,idx].clone()
        scores[ids,idx]=-1e9
        val,k=scores.max(1)
        margin=correct-torch.maximum(other,val)
        if i%20==0:print(i,'old,new',*[float((margin[m]>0).float().mean()) for m in (old,~old)])
        if i==80:break
        gap=(torch.where(old,1.,1.5)-margin).clamp_min(0)
        take=(gap>.005).nonzero().flatten()
        diff=torch.zeros(len(take),len(classes))
        t=torch.arange(len(take))
        diff[t,k[take]]=-gap[take]*(val[take]>=other[take])*.45
        diff[t,idx[take]]=gap[take]*.85
        delta+=P[:,take]@diff
    W[classes]+=delta.T
    model.output=projection
    torch.save(model.state_dict(),folder/'aligned.pt')
if __name__=='__main__':
    f=features()
    torch.save(f,folder/'records.pt')
    fit(*f)
