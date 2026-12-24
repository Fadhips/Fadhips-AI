"""Train the two offline understanding models from data28.py outputs."""
from latih_intent import ROOT,N,buckets,encode,TfidfVectorizer,np,json
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPRegressor
from collections import Counter
from pathlib import Path
import hashlib,sys,re
data=Path(sys.argv[1])
def split(s):
    return int(hashlib.sha256(s.lower().encode()).hexdigest(),16)%10==0
def save(name,m):
    (ROOT/('model/'+name+'.json')).write_text(json.dumps(m,separators=(',',':'))+'\n')
def tasks():
    seed={
      'coding':'butuh web pribadi|minta laman profil|mau situs web|tampilkan angka genap pakai python|pengen halaman html|cetak angka ganjil javascript|tulisin kode python|write html|tolong bikin website|lihat deret angka di js|web portofolio|butuh script',
      'hitung':'berapa jumlahnya|berapa sisanya|punya 20 lalu mendapat 3 lagi|sisa berapa buah|masing masing isinya 5 berapa semuanya|diberikan ke teman berapa sisa',
      'ringkas':'rangkum dong|buat ringkasan|ambil inti|ringkasin|simpulkan|intisari teks|persingkat teks|poin utama|inti paragraf',
      'tulis':'tulis ulang|parafrasekan|ubah jadi formal|bikin lebih baku|rapikan kalimat',
      'belajar':'mau belajar dari awal|ingin pelajari python|mulai belajar html|belajar dari nol|pelajarin python|ajari html|ajari javascript dasar',
      'cerita':'mau cerita|boleh curhat|pengen cerita sebentar|ingin curhat nih|bisa dengerin aku|butuh teman cerita',
      'lelah':'lagi lelah|capek banget|capek belajar|capek kerja|lelah sama tugas|kecapean',
      'arti':'apa itu python|apa itu html|jelaskan javascript|arti css|maksud html|apa pengertian python|definisi web',
      'banding':'apa bedanya|beda apa|apa perbedaan|bedain keduanya|bandingkan',
      'lain':'cerita lucu|buat cerita|ingin tahu|harga terbaru|jangan buat kode|kabar hari ini|siapa namamu|halo'}
    def key(s):return re.sub('[^a-z0-9]','',s.lower())
    seen={key(x) for x in re.findall(r"\['\w+','([^']+)'",(ROOT/'training/eval28.cjs').read_text())}
    train=[];test=[];cnt=Counter()
    for line in (data/'task.jsonl').open():
        src,label,q=json.loads(line)
        q=q[:190]
        if key(q) in seen:continue
        seen.add(key(q))
        val=split(q)
        cnt[src,val]+=1
        (test if val else train).append((q,label))
    print('train/validation',[(s,cnt[s,False],cnt[s,True]) for s in sorted(set(s for s,v in cnt))],flush=True)
    for label,samples in seed.items():
        for s in samples.split('|'):
            for a in ['','aku ','saya ','gue ','gw ','coba ','tolong ','bisa ','aku lagi ']:
                for b in ['',' ya',' dong',' nih',' kak',' ga']:
                    q=a+s+b
                    if key(q) not in seen:train.append((q,label))
    vec=TfidfVectorizer(analyzer=buckets,lowercase=False,vocabulary={i:i for i in range(N)},binary=True)
    X=vec.fit_transform(q for q,y in train)
    y=[y for q,y in train]
    net=SGDClassifier(loss='modified_huber',alpha=.00001,max_iter=32,random_state=28,average=True).fit(X,y)
    scale=np.max(abs(net.coef_),axis=1)/127
    w=np.rint(net.coef_/scale[:,None]).astype('int8')
    save('paham',dict(labels=net.classes_.tolist(),bias=net.intercept_.tolist(),scale=scale.tolist(),idf=encode(vec.idf_.astype('<f4')),weights=encode(w.T)))
    pred=net.classes_[(vec.transform(q for q,y in test)@w.T*scale+net.intercept_).argmax(1)]
    truth=np.array([y for q,y in test])
    print('tasks',len(train),len(test),np.mean(pred==truth),Counter(truth))
    print('recall',[(k,np.mean(pred[truth==k]==k).item()) for k in set(truth)])
def passages():
    train=[];test=[];cnt=Counter()
    def terms(s):return set(re.findall('[a-z0-9]+',s.lower()))
    for line in (data/'passage.jsonl').open():
        src,body,target=json.loads(line)
        sent=re.split(r'(?<=[.!?])\s+|[\r\n]+',body.strip())[:30]
        if len(sent)<2:continue
        sets=list(map(terms,sent));ref=terms(target)
        freq=Counter(w for row in sets for w in row)
        n=len(sent);features=[];scores=[]
        for i,(row,s) in enumerate(zip(sets,sent)):
            l=len(row)
            features.append([i/(n-1),int(i==0),int(i==n-1),min(l,50)/50,sum(freq[w]-1 for w in row)/max(1,l*(n-1)),int('?' in s),int(bool(re.search('[0-9]',s))),n/30])
            scores.append(2*len(row&ref)/max(1,l+len(ref)))
        if max(scores)==min(scores):continue
        val=split(body);cnt[src,val]+=1
        (test if val else train).append((features,scores))
    X=np.vstack([x for x,y in train]);Y=np.concatenate([y for x,y in train])
    model=MLPRegressor(hidden_layer_sizes=(16,),max_iter=30,random_state=28).fit(X,Y)
    save('baca',dict(w=model.coefs_[0].tolist(),b=model.intercepts_[0].tolist(),out=model.coefs_[1].ravel().tolist(),bias=model.intercepts_[1][0]))
    print('passage',len(train),len(test),len(Y),cnt)
    results=[(y[model.predict(x).argmax()],y[0]) for x,y in test]
    print('mean overlap model, first',np.mean(results,axis=0))
if __name__=='__main__':
    tasks()
    passages()
