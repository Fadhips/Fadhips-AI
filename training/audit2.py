"""Measure tokenizer coverage on supplementary sample files. No text is exported."""
from pathlib import Path
from functools import lru_cache
import sys,json
from bpe import BPE

def samples(folder):
    for f in ['tegar','intisari','3_data','0_val','2_val','4_train','id-ID']:
        p=folder/(f+'.jsonl' if f!='4_train' else f+'.json')
        with p.open() as src:
            for line in (json.load(src) if f=='4_train' else src):
                try:d=json.loads(line) if isinstance(line,str) else line
                except json.JSONDecodeError:
                    yield f,None
                    continue
                if f=='id-ID' and d['partition']=='train':continue
                if f in ('intisari','tegar'):texts=[m['content'] for m in d.get('messages',d.get('conversations'))]
                elif f=='3_data':texts=[d['instruction'],d['response']]
                elif f=='4_train':texts=[d['instruction'],d['input'],d['output']]
                elif f=='0_val':texts=[d['slang'],d['meaning']]
                elif f=='2_val':texts=[d['dialogue']]
                else:texts=[d['utt']]
                yield f,texts

if __name__=='__main__':
    folder,pairs=map(Path,sys.argv[1:])
    vocab=list(map(tuple,json.loads(pairs.read_text())))
    models=[BPE(vocab[:764]),BPE(vocab)]
    @lru_cache(maxsize=130000)
    def count(piece):return tuple(len(b.encode(piece)) for b in models)
    audit={}
    for tag,texts in samples(folder):
        r=audit.setdefault(tag,dict(valid=0,invalid=0,tokens_old=0,tokens_new=0))
        if texts is None:
            r['invalid']+=1
            continue
        r['valid']+=1
        for t in texts:
            for p in BPE.pieces(t):
                old,new=count(p)
                r['tokens_old']+=old
                r['tokens_new']+=new
    print(json.dumps(audit,indent=2))
