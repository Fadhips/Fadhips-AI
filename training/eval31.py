"""Probe the imported GGUF, greedy decoding, no assistant routing."""
from urllib.request import Request,urlopen
import sys,re,json,hashlib
from pathlib import Path
cases=[
('arti','menurutmu apa itu ram',r'ram.*sementara'),
('arti','coba jelaskan cpu itu apa',r'cpu.*prosesor'),
('arti','pengertian python apa ya',r'python.*bahasa pemrograman'),
('arti','aku penasaran arti token',r'token.*potongan teks'),
('arti','kasih tahu aku soal dataset',r'dataset.*kumpulan'),
('arti','maksudnya gpu apaan',r'gpu.*prosesor'),
('arti','boleh jelasin arti chatbot',r'chatbot.*percakapan'),
('arti','kalau loop itu apa sih',r'loop.*berulang'),
('arti','aku belum ngerti apa itu variabel',r'variabel.*nilai'),
('arti','sebenarnya bug itu apa ya',r'bug.*kesalahan'),
('arti','apa maksud dari fungsi',r'fungsi.*kode'),
('arti','jelaskan dong apa itu linux',r'linux.*kernel'),
('arti','apa arti ai menurutmu',r'ai.*kecerdasan buatan'),
('arti','aku mau tau soal algoritma',r'algoritma.*langkah'),
('arti','tolong jelasin boolean dong',r'boolean.*true.*false'),
('arti','apa itu tokenizer sih',r'tokenizer.*memecah'),
('sosial','hallo fadhips apa kabarmu',r'siap|baik'),
('sosial','hei kamu siapa sih',r'fadhips'),
('sosial','makasih ya udah bantu',r'sama.sama'),
('sosial','hai selamat pagi ya',r'pagi'),
('kode','buat kode python halo',r"""^print\(["']Halo["']\)$"""),
('kode','coba tulisin hello world di python',r"""^print\(["']Hello,? [Ww]orld!?["']\)$"""),
('kode','aku minta contoh fungsi tambah python',r'def tambah.*return a *\+ *b'),
('kode','buatkan html judul halo',r'<h1>halo</h1>'),
('kontrol','halo','halo.*fadhips'),
('kontrol','apa itu ram','ram.*sementara'),
('kontrol','apa itu cpu','cpu.*prosesor'),
('kontrol','apa itu python','python.*bahasa pemrograman'),
('kontrol','siapa kamu','fadhips')]
def key(q):return re.sub('[^a-z0-9]','',q.lower())
def run(cases):
 from collections import Counter
 scores=Counter()
 for group,q,regex in cases:
    body=dict(model=sys.argv[1],prompt=q,stream=False,options=dict(num_ctx=8192,num_predict=40,temperature=0))
    r=json.load(urlopen(Request('http://127.0.0.1:11434/api/generate',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=180))
    a=r['response'].strip()
    ok=bool(re.search(regex,a,re.I|re.S)) and r.get('done_reason')!='length'
    scores[group]+=ok
    print(json.dumps([group,q,a,ok],ensure_ascii=False),flush=True)
 print(dict(scores),sum(scores.values()),len(cases))
if __name__=='__main__':run(cases)
