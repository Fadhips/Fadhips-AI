"""Conditional autoregressive code model. All web markup here is training data only."""
import re, random, json, base64, sys, hashlib, ast, itertools
from pathlib import Path
import torch
from torch import nn
torch.set_num_threads(2)
torch.manual_seed(230)
rng=random.Random(230)
colors={'biru':'#174ea6','hijau':'#06705d','merah':'#ac2332','ungu':'#673ab7','hitam':'#181818','jingga':'#bc4500'}
ops={'tambah':'+','kurang':'-','kali':'*','bagi':'/'}
def pairs():
 for color,control,topic in itertools.product(['',*colors],['','tombol','form'],['halo','belajar','profil','produk']):
    heading={'halo':'Halo, dunia!','belajar':'Belajar coding','profil':'Profil saya','produk':'Produk kami'}[topic]
    css='\n  <style>\n    body { max-width: 42rem; margin: 8vh auto; padding: 1rem; font: 18px system-ui; }\n    h1 { color: '+colors[color]+'; }\n  </style>' if color else ''
    extra={'':'','tombol':"""
  <button type="button">Klik aku</button>
  <script>
    document.querySelector('button').onclick = () => {
      document.querySelector('p').textContent = 'Tombol berhasil diklik!';
    };
  </script>""",'form':"""
  <form>
    <label>Nama <input required></label>
    <button type="submit">Sapa</button>
  </form>
  <script>
    document.querySelector('form').onsubmit = event => {
      event.preventDefault();
      document.querySelector('p').textContent = 'Halo, ' + document.querySelector('input').value + '!';
    };
  </script>"""}[control]
    yield ['html',topic,color,control],f'''<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Latihan</title>{css}
</head>
<body>
  <h1>{heading}</h1>
  <p>Ini halaman web pertamaku.</p>{extra}
</body>
</html>'''
 for color,value in colors.items():
    yield ['css',color],'body { font: 18px system-ui; }\nh1 { color: '+value+'; }'
 for lang in ['python','javascript']:
    py=lang=='python'
    yield [lang,'halo'],'print("Halo, dunia!")' if py else 'console.log("Halo, dunia!");'
    for op,sign in ops.items():
        yield [lang,op],f'def {op}(a, b):\n    return a {sign} b\n\nprint({op}(6, 3))' if py else f'function {op}(a, b) {{\n  return a {sign} b;\n}}\nconsole.log({op}(6, 3));'
    for n in [3,5,7,8,10,12,15,20]:
        for mode,start,step in [('loop',1,1),('genap',2,2),('ganjil',1,2),('nol',0,1)]:
            yield [lang,mode,str(n)],f'for i in range({start}, {n} + 1, {step}):\n    print(i)' if py else f'for (let i = {start}; i <= {n}; i += {step}) console.log(i);'
 for key,body in [('faktorial','import math\nprint(math.factorial(5))'),('urut','print(sorted([5, 1, 3]))'),('rata','data = [75, 80, 90]\nprint(sum(data) / len(data))'),('input','nama = input("Nama kamu? ")\nprint("Halo", nama)'),('persegi','sisi = 5\nprint(sisi ** 2)'),('biner','from bisect import bisect_left\ndata = [1, 3, 5, 7, 9]\ni = bisect_left(data, 7)\nprint(i if i < len(data) and data[i] == 7 else -1)'),('json','import json\nprint(json.dumps({"b": 2, "a": 1}, sort_keys=True))')]:
    yield ['python',key],body

def lex(s):
 return re.findall(r"[A-Za-z_]+|[0-9]+| +|.",s,re.S)
def corpus(path):
 # Untrusted data, never executed. Use short, parseable examples with basic numerical or display operations.
 for line in path.open():
    for m in json.loads(line)['messages']:
        if m['role']!='assistant':continue
        for lang,s in re.findall(r'\x60{3}(python|javascript|js|css|html)\n(.{12,800}?)\x60{3}',m['content'],re.S):
            if not s.isascii() or re.search(r'http|import |exec|eval|subprocess|secret|password|token|open\(|__|fetch|cookie|system\(|key|socket|\x60',s,re.I):continue
            if lang=='python':
                try:ast.parse(s)
                except SyntaxError:continue
            yield ['javascript' if lang=='js' else lang],s.strip()

def main(source,out,base=None):
 out.mkdir(exist_ok=True)
 rows=list(pairs())
 features=sorted({word for keys,_ in rows for word in keys if word})
 tokens=['','<eos>','<unk>']+sorted({w for _,s in rows for w in lex(s)})
 ids={t:i for i,t in enumerate(tokens)}
 context=16
 def encode(keys,s):
    cond=[float(k in keys)*4 for k in features]
    seq=[0]*context+[ids.get(w,2) for w in lex(s)]+[1]
    return [(seq[i-context:i],cond,seq[i]) for i in range(context,len(seq)) if seq[i]!=2]
 emb=nn.Embedding(len(tokens),16)
 net=nn.Sequential(nn.Linear(context*16+len(features),256),nn.ReLU(),nn.Linear(256,192),nn.ReLU(),nn.Linear(192,len(tokens)))
 params=[*emb.parameters(),*net.parameters()]
 if base:
    checkpoint=json.loads(base.read_text())
    assert checkpoint['tokens']==tokens and checkpoint['features']==features
    with torch.no_grad():
        for p,b in zip(params,checkpoint['weights']):p.copy_(torch.frombuffer(bytearray(base64.b64decode(b)),dtype=torch.float32).view_as(p))
 def stage(rows,steps,lr):
    samples=[x for keys,s in rows for x in encode(keys,s)]
    print('sequences',len(rows),'targets',len(samples),flush=True)
    x,f,y=map(torch.tensor,zip(*samples))
    opt=torch.optim.AdamW(params,lr=lr)
    def logits(a,b):return net(torch.cat((emb(a).flatten(1),b),1))
    for i in range(steps):
        idx=torch.randint(len(y),(384,))
        loss=nn.functional.cross_entropy(logits(x[idx],f[idx]),y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (i+1)%100==0:
            print(i+1,round(loss.item(),6),flush=True)
            if lr<.004:
                with torch.no_grad():
                    wrong=sum(int((logits(a,b).argmax(-1)!=c).sum()) for a,b,c in zip(x.split(1024),f.split(1024),y.split(1024)))
                print('wrong tokens',wrong,flush=True)
                if wrong==0 and i>=299:break
 if not base and source.is_file():
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='30860240458408001e48371e2009da400062b65097e508fe5ffb6ba38b73de7a'
    stage(list(corpus(source)),300,.004)
 train=[(k,v) for k,v in rows if not ('html' in k and 'produk' in k and k[2] in ['merah','jingga']) and not ('javascript' in k and '12' in k and 'nol' not in k)]
 stage(train,2200,.002 if not base else .0003)
 print('parameters',sum(p.numel() for p in params),flush=True)
 data=dict(features=features,tokens=tokens,context=context,shapes=[list(p.shape) for p in params],weights=[base64.b64encode(p.detach().numpy().astype('<f4').tobytes()).decode() for p in params])
 (out/'coder.json').write_text(json.dumps(data,separators=(',',':')))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
