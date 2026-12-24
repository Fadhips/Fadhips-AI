"""Expanded CPU code trainer. Keep v2.3 training pairs and add three languages."""
from kode23 import pairs as previous, lex, corpus, ops, torch,nn,Path,sys,json,base64,hashlib
torch.manual_seed(270)

def pairs():
 yield from previous()
 for op,sign in ops.items():
    yield ['typescript',op],f'function {op}(a: number, b: number): number {{\n  return a {sign} b;\n}}\nconsole.log({op}(6, 3));'
    yield ['php',op],f'<?php\nfunction {op}($a, $b) {{\n  return $a {sign} $b;\n}}\necho {op}(6, 3);'
 yield ['php','halo'],'<?php\necho "Halo, dunia!";'
 yield ['typescript','halo'],'const pesan: string = "Halo, dunia!";\nconsole.log(pesan);'
 for n in [3,5,7,8,10,12,15,20]:
    for mode,start,step in [('loop',1,1),('genap',2,2),('ganjil',1,2),('nol',0,1)]:
        yield ['php',mode,str(n)],f'<?php\nfor ($i = {start}; $i <= {n}; $i += {step}) echo $i, PHP_EOL;'
        yield ['typescript',mode,str(n)],f'for (let i: number = {start}; i <= {n}; i += {step}) console.log(i);'
 for table in ['siswa','produk','pelanggan','buku']:
    for mode,clause in [('semua','*'),('jumlah','COUNT(*)'),('nama','nama')]:
        yield ['sql',table,mode],f'SELECT {clause} FROM {table};'
    yield ['sql',table,'urut'],f'SELECT * FROM {table} ORDER BY nama ASC;'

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
 net=nn.Sequential(nn.Linear(context*16+len(features),1536),nn.ReLU(),nn.Linear(1536,1440),nn.ReLU(),nn.Linear(1440,len(tokens)))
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
        if i==600:opt.param_groups[0]["lr"]=.00025
        idx=torch.randint(len(y),(384,))
        loss=nn.functional.cross_entropy(logits(x[idx],f[idx]),y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (i+1)%100==0:
            print(i+1,round(loss.item(),6),flush=True)
            if lr<.0015:
                with torch.no_grad():
                    wrong=sum(int((logits(a,b).argmax(-1)!=c).sum()) for a,b,c in zip(x.split(1024),f.split(1024),y.split(1024)))
                print('wrong tokens',wrong,flush=True)
                if wrong==0 and i>=299:break
 if not base and source.is_file():
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='30860240458408001e48371e2009da400062b65097e508fe5ffb6ba38b73de7a'
    stage(list(corpus(source)),160,.0015)
 train=rows
 stage(train,1500,.00085 if not base else .0003)
 print('parameters',sum(p.numel() for p in params),flush=True)
 data=dict(features=features,tokens=tokens,context=context,shapes=[list(p.shape) for p in params],weights=[base64.b64encode(p.detach().numpy().astype('<f4').tobytes()).decode() for p in params])
 (out/'coder.json').write_text(json.dumps(data,separators=(',',':')))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
