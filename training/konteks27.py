"""Recognise informal context references. Never use private chat records."""
from latih_intent import ROOT,N,buckets,encode,TfidfVectorizer,LinearSVC,np,json
seed={
 'contoh':'contohnya|kasih contohnya|contoh konkretnya|contoh nyata|bisa kasih gambaran|misalnya gimana|ada contoh ga|contoh penerapannya|contoh dalam kehidupan sehari hari|kasi contoh yg tadi|contohnya apa',
 'arti':'maksudnya apa|aku belum paham maksudnya|apa artinya|artinya gimana|maksud yg tadi|jelasin ulang maksudnya|itu apaan|maksudnya gmn|apa definisinya',
 'sederhana':'bahasa awam|aku belum ngerti|masih bingung|yang gampang dipahami|jelasin lebih simpel|pakai bahasa sederhana|aku gak paham|aku ga ngerti|gak mudeng|lebih mudah dipahami|lebih singkat aja|jelasin kayak anak kecil',
 'pertama':'yg pertama|yang kesatu|nomor satu|nomor 1|jelasin yang pertama|yg ke 1|yang awal tadi|poin pertama',
 'kedua':'yg kedua|yang ke dua|nomor dua|nomor 2|jelasin yg kedua|yg ke 2|poin kedua|yang kedua tadi',
 'ulang':'ulang jawabanmu|ulangi jawaban tadi|tampilkan lagi jawaban sebelumnya|ulangi penjelasannya|ulangin dong|bisa diulang|jawabanmu sebelumnya',
 'lain':'aku bingung soal hidup|harga hari ini|apa itu cpu|contoh kode python|cara bikin website|siapa nama saya|pertama kali|jam dua|satu tambah dua|saya mau curhat|apa arti baper|nama kedua orang tuaku|aku paham|buat contoh html'}
rows={}
for line in (ROOT/'training/parafrasa.txt').read_text().splitlines():
 label,*qs=line.split('|')
 for q in qs:rows[q]=label if label in ('ulang','contoh') else 'lain'
for label,samples in seed.items():
 for s in samples.split('|'):
    for a in ['','tolong ','coba ','terus ','kalo ','kalau ','lah ','bisa ','eh ','boleh ']:
        for b in ['',' kak',' dong',' ya',' deh',' nih',' sih']:rows[a+s+b]=label
vec=TfidfVectorizer(analyzer=buckets,lowercase=False,vocabulary={i:i for i in range(N)},binary=True)
X=vec.fit_transform(rows.keys())
net=LinearSVC(C=2,dual=True,random_state=270).fit(X,list(rows.values()))
scale=np.max(abs(net.coef_),axis=1)/127
weights=np.rint(net.coef_/scale[:,None]).astype('int8')
model=dict(labels=net.classes_.tolist(),bias=net.intercept_.tolist(),scale=scale.tolist(),idf=encode(vec.idf_.astype('<f4')),weights=encode(weights.T))
(ROOT/'model/konteks.json').write_text(json.dumps(model,separators=(',',':'))+'\n')
print('Context training',len(rows),len(net.classes_))
