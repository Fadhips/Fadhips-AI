"""Extend legacy BPE without changing the segmentation of known lesson words."""
from collections import Counter,defaultdict
from functools import lru_cache
import json,sys,heapq,hashlib
from pathlib import Path
from bpe import BPE,merge

ROOT=Path(__file__).resolve().parent

def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)

def sources(data):
    path=data/'Reasoning87/full_train_no_reasoning.jsonl'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='30860240458408001e48371e2009da400062b65097e508fe5ffb6ba38b73de7a'
    for d in rows(path):
        yield 'opus',d['category'],[m['content'] for m in d['messages'] if m['role']!='system']
    for q,a in json.loads((data/'scratch/aya-id.json').read_text()):
        yield 'aya','',[q,a]
    for d in rows(data/'scratch/0_train_split.jsonl'):
        yield 'gaul','',[d['slang'],d['meaning']]
    for d in rows(data/'scratch/2_train_split.jsonl'):
        yield 'dialog','',[d['dialogue']]
    for d in rows(data/'scratch/id-ID.jsonl'):
        if d['partition']=='train':yield 'massive',d['intent'],[d['utt']]
    for d in rows(data/'UltraTerminal/data/hard.jsonl'):
        if d['training_admissible'] is True and d['source_license']=='Apache-2.0' and json.loads(d['source_record_json']).get('split')=='train' and d['task_id'].startswith(('media-','cli-raft-log-sim','candidate-0036-software-data','candidate-2072-software-data','candidate-2517-software-data','rtl-direct-cache-tag')):
            yield 'ultra',d['task_id'],[d['instruction']]

def extend(base,data,out):
    bpe=BPE(list(map(tuple,json.loads((base/'pairs.json').read_text()))))
    assert len(bpe.parts)==1024
    protected=set()
    for name in ['data','chat20','gaul20','ultra112','aksi112','parafrasa']:
        for line in (ROOT/(name+'.txt')).read_text().splitlines():
            for word in bpe.pieces(line.replace('|',' ')):
                ids=bpe.encode(word)
                protected.update(zip(ids,ids[1:]))
    freq=Counter()
    counts=Counter()
    for source,_,texts in sources(data):
        counts[source]+=1
        weight={'opus':1,'aya':10,'gaul':100,'dialog':30,'massive':20,'ultra':3}[source]
        for s in texts:
            for w in bpe.pieces(s):
                if 1<len(w)<=36 and w.isalpha():freq[w]+=weight
    print('Sumber',dict(counts),flush=True)
    mass=Counter()
    words={}
    links=defaultdict(set)
    def update(w,sign):
        seq=words[w]
        for pair,n in Counter(zip(seq,seq[1:])).items():
            if pair in protected:continue
            mass[pair]+=sign*freq[w]*n
            if sign>0:links[pair].add(w)
            else:links[pair].discard(w)
            if ready:heapq.heappush(queue,(-mass[pair],pair))
    ready=False
    for w in sorted(freq):
        if freq[w]<3:continue
        words[w]=bpe.encode(w)
        update(w,1)
    queue=[(-n,p) for p,n in mass.items()]
    heapq.heapify(queue)
    ready=True
    pairs=list(bpe.pairs)
    for code in range(1024,8192):
        while True:
            n,p=heapq.heappop(queue)
            if -n==mass[p] and n<0:break
        for w in sorted(links[p]):
            update(w,-1)
            words[w]=merge(words[w],p,code)
            update(w,1)
        pairs.append(p)
    assert len(set(pairs))==7932
    (out/'pairs.json').write_text(json.dumps(pairs,separators=(',',':')))
    print('Kosakata',len(pairs)+260,flush=True)

def tokenize(data,out):
    bpe=BPE(list(map(tuple,json.loads((out/'pairs.json').read_text()))))
    @lru_cache(maxsize=180000)
    def encode(w):return bpe.encode(w)
    def tokens(t):return [v for w in bpe.pieces(t) for v in encode(w)]
    import array,statistics
    lens=[]
    counts=Counter()
    with (out/'corpus.bin').open('wb') as raw,(out/'index.jsonl').open('w') as idx:
        for source,label,texts in sources(data):
            pieces=[tokens(t) for t in texts]
            if source=='opus':
                lens.extend(len(q)+len(a)+3 for q,a in zip(pieces[::2],pieces[1::2]))
            counts[source]+=sum(map(len,pieces))
            print(json.dumps([source,label,raw.tell()//2,list(map(len,pieces))]),file=idx)
            for ids in pieces:array.array('H',ids).tofile(raw)
    print('Token',dict(counts),'Opus',len(lens),'median',statistics.median(lens),'muat',sum(n<=4096 for n in lens),flush=True)

if __name__=='__main__':
    base,data,out=map(Path,sys.argv[1:])
    extend(base,data,out)
    tokenize(data,out)
