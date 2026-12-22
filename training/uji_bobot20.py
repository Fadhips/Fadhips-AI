"""Perbandingan tanpa glosarium, klasifikasi, kalkulator, maupun internet."""
import argparse,json,hashlib
from pathlib import Path
from lanjut import load,read,build,ROOT
from fadhips import torch,words,nn
from latih_chat20 import new_data
from variasi20 import augment

@torch.inference_mode()
def run(folder,extend=None):
    model,bpe=load(folder)
    model.eval()
    base=read('data.txt')
    sets={'variasi':read('uji.txt')}
    for name in ['uji_bebas','uji_baru']:
        sets[name]={q:base['apa itu '+v] for q,v in read(name+'.txt').items()}
    sets['dialog']=read('evaluasi20.txt')
    sets['gaul']={'kak apa arti '+w+' sih':'Artinya '+a+'.' for w,a in read('gaul20.txt').items()}
    sets['gaul_baru']={'permisi '+w+' itu maksudnya apa ya':'Artinya '+a+'.' for w,a in read('gaul20.txt').items()}
    old,_=build(bpe)
    new,_,_=new_data(bpe)
    def question(ids):
        return tuple(ids[1:ids.index(2)])
    all_rows=old+new+sum(augment(bpe),[])
    if extend:extend(sets,all_rows,bpe)
    train={question(x) for x,y,a in all_rows}
    print('Pertanyaan latihan unik',len(train),'gabungan',len(all_rows),flush=True)
    result={'sha256':hashlib.sha256((folder/'weights.json').read_bytes()).hexdigest(),'sets':{}}
    for label,pairs in sets.items():
        seqs={}
        output={}
        for q in pairs:
            ids=bpe.encode(' '.join(words(q)))
            assert tuple(ids) not in train, q
            seqs[q]=[1]+ids+[2]
        while seqs:
            keys=list(seqs)
            x=nn.utils.rnn.pad_sequence([torch.tensor(seqs[q]) for q in keys],batch_first=True)
            tokens=model(x)[torch.arange(len(keys)),[len(seqs[q])-1 for q in keys]].argmax(-1).tolist()
            for q,token in zip(keys,tokens):
                ids=seqs[q]
                if token>=4:ids.append(token)
                if token<4 or len(ids)>=64:
                    output[q]=bpe.decode(ids[ids.index(2)+1:]).strip()
                    del seqs[q]
        score=sum(output[q]==a for q,a in pairs.items())
        print(folder.name,label,score,'/',len(pairs),flush=True)
        result['sets'][label]=[dict(q=q,expected=a,output=output[q]) for q,a in pairs.items()]
    return result

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    torch.set_num_threads(1)
    args.out.write_text(json.dumps(run(args.folder),ensure_ascii=False,indent=2)+'\n')
