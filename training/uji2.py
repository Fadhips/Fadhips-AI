"""Re-run the fixed 1.12 raw test panel with the same 64-position scoring budget."""
import json,sys,torch
from pathlib import Path
from lanjut import load,ROOT
from latih2 import features

@torch.inference_mode()
def evaluate(base,sets=None,limit=64):
    net,bpe=load(base)
    net.eval()
    report={}
    if sets is None:sets=json.loads((ROOT/'hasil112.json').read_text())['sets']
    for group,rows in sets.items():
        seqs=[[1]+bpe.encode(r['q'])+[2] for r in rows]
        pending=list(range(len(rows)))
        while pending:
            batch=[torch.tensor(seqs[i]) for i in pending]
            x=torch.nn.utils.rnn.pad_sequence(batch,batch_first=True)
            h=features(net,x)[torch.arange(len(batch)),[len(b)-1 for b in batch]]
            preds=net.head[1](h).argmax(-1).tolist()
            nxt=[]
            for i,tok in zip(pending,preds):
                if tok<4:continue
                seqs[i].append(tok)
                if len(seqs[i])<limit:nxt.append(i)
            pending=nxt
        out=[bpe.decode(x[x.index(2)+1:]).strip() for x in seqs]
        report[group]=[sum(r['output']==r['expected'] for r in rows),sum(r['expected']==a for r,a in zip(rows,out)),len(rows)]
        print(group,report[group],flush=True)
    return report

if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(evaluate(Path(sys.argv[1])),indent=2)+'\n')
