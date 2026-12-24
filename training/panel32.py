"""Generate a separate random panel. Keep outputs sealed until candidate freeze."""
import sys,random,json,subprocess,tempfile,ast,re
from pathlib import Path
from urllib.request import Request,urlopen
names=['tambah','kurang','kali','kapital','urut','total','genap']
tasks=['penjumlahan dua angka','pengurangan dua angka','perkalian dua angka','ubah teks menjadi huruf besar','mengurutkan list','jumlah semua elemen list','ambil bilangan genap dari list']
args=['(6, 3)']*3+['("halo")']+['([3, 2, 1])']*3
def panel(seed):
 rng=random.Random(seed)
 for name,desc in zip(names,tasks):
    for t in rng.sample(['boleh bikinin fungsi {} pakai python','coba tulis fungsi {} python ya','tolong buat kode python untuk fungsi {}','aku minta python fungsi {} dong','bisakah bikin fungsi {} di python','kasih kode fungsi python {} dong','tolong tuliskan fungsi {} dalam python'],2):
        yield 'kode',name,t.format(name)
    yield 'makna',name,rng.choice(['coba bikin fungsi python untuk {}','saya perlu fungsi python buat {}','tulis fungsi python buat {} dong']).format(desc)
    yield 'lanjut',name,rng.choice(['kasih contoh pemakaiannya','contoh cara memanggilnya dong','gimana contoh pakainya','tunjukkan contoh pemanggilannya'])
def isolated(code,name):
    # Strict structural allowlist, then isolated Python with independent examples.
    ref=['return a + b','return a - b','return a * b','return s.upper()','return sorted(x)','return sum(x)','return [n for n in x if n % 2 == 0]']
    sig=['a,b']*3+['s','x','x','x']
    checks=['(-3,5)==2 and tambah(0,7)==7','(-3,5)==-8 and kurang(0,7)==-7','(-3,5)==-15 and kali(0,7)==0','("Abc")=="ABC" and kapital("")==""','([4,-1,0])==[-1,0,4] and urut([])==[]','([9,-1,0])==8 and total([])==0','([1,-2,0,5])==[-2,0] and genap([])==[]']
    i=names.index(name)
    expected=f'def {name}({sig[i]}):\n    {ref[i]}'
    try:
        if ast.dump(ast.parse(expected))!=ast.dump(ast.parse(code)):return False
        with tempfile.TemporaryDirectory() as d:
            r=subprocess.run([sys.executable,'-IS','-c',code+'\nassert '+name+checks[i]],cwd=d,env={},capture_output=True,timeout=3)
            return r.returncode==0
    except (ValueError,SyntaxError,subprocess.TimeoutExpired):return False
def generate(model,q):
    data=dict(model=model,prompt=q,stream=False,options=dict(num_ctx=8192,num_predict=48,temperature=0))
    req=Request('http://127.0.0.1:11434/api/generate',json.dumps(data).encode(),{'Content-Type':'application/json'})
    return json.load(urlopen(req,timeout=180))['response'].strip()
def main():
    model=sys.argv[1];rows=json.loads(Path(sys.argv[2]).read_text())
    for g,name,q in rows:
        if g=='lanjut':
            prior='buat fungsi '+name+' python'
            code=generate(model,prior)
            q=prior+'\nJawab: '+code+'\nTanya: '+q
            a=generate(model,q)
            ok=isolated(code,name) and a=='print('+name+args[names.index(name)]+')'
        else:
            a=generate(model,q)
            ok=isolated(a,name)
        print(json.dumps([g,name,q,a,ok]),flush=True)
if __name__=='__main__':main()
