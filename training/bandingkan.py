from lanjut import load,read,ROOT,build
from fadhips import torch,words
from pathlib import Path
import sys,json
torch.set_num_threads(1)
@torch.inference_mode()
def predict(model,bpe,qs):
    pending={}
    for q in qs:
        ids=[1]+bpe.encode(' '.join(words(q)))+[2]
        pending[q]=(ids,len(ids))
    output={}
    while pending:
        batch=list(pending)
        for start in range(0,len(batch),40):
            keys=batch[start:start+40]
            seqs=[torch.tensor(pending[q][0]) for q in keys]
            x=torch.nn.utils.rnn.pad_sequence(seqs,batch_first=True)
            ids=model(x)[torch.arange(len(keys)),[len(s)-1 for s in seqs]].argmax(-1).tolist()
            for q,token in zip(keys,ids):
                seq,n=pending[q]
                if token>=4:seq.append(token)
                if token<4 or len(seq)>=64:
                    output[q]=bpe.decode(seq[n:]).strip()
                    del pending[q]
    return output

base=read('data.txt')
sets={'variasi':read('uji.txt')}
for title,name in [('bebas','uji_bebas.txt'),('baru','uji_baru.txt')]:
    sets[title]={q:base['apa itu '+k] for q,k in read(name).items()}
data={}
for label,path in zip(['1.0','1.1'],sys.argv[1:]):
    model,bpe=load(Path(path))
    model.eval()
    data[label]={}
    for title,qs in sets.items():
        answers=predict(model,bpe,qs)
        data[label][title]=[dict(q=q,expected=a,output=answers[q]) for q,a in qs.items()]
        print(label,title,sum(answers[q]==a for q,a in qs.items()),len(qs),flush=True)
if len(data)==2:
    (ROOT/'perbandingan.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
