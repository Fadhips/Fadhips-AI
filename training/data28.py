"""Convert licensed local snapshots into temporary training records. No raw text goes into releases."""
import json,re,sys
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
data,scratch,opus=map(Path,sys.argv[1:4])
def reviewed(kind):
 # Optional, manually reviewed JSONL. No downloading or executing dataset code.
 for path in sys.argv[4:]:
    for line in Path(path).open():
        r=json.loads(line)
        if r.get('approved') is not True or not r.get('license') or not r.get('source'):
            raise ValueError('Periksa lisensi dan asal data')
        if r['kind'] not in ('task','passage'):raise ValueError('Jenis tidak didukung')
        if r['kind']!=kind:continue
        if kind=='task':
            if r['label'] not in 'coding hitung ringkas tulis belajar cerita lelah arti banding lain'.split():
                raise ValueError('Label tidak didukung')
            yield r['source'],r['label'],r['prompt']
        else:yield r['source'],r['body'],r['reference']
def read(p):
 for line in p.open():
    try:yield json.loads(line)
    except ValueError:continue
def parquet(name,columns,limit):
 p=data/(name+'.parquet')
 count=0
 for batch in pq.ParquetFile(p).iter_batches(1024,columns=columns):
    for r in batch.to_pylist():
        yield r
        count+=1
        if count>=limit:return
def labels(q):
 for label,regex in [('coding',r'\b(?:python|javascript|html|typescript|sql|css|php|write a program|kode program|source code)\b'),('ringkas',r'\b(?:summarize|summarise|ringkas|rangkum|summary)\b'),('tulis',r'\b(?:rewrite|rephrase|tulis ulang|parafrase)\b'),('banding',r'\b(?:versus|difference between|compare|perbedaan|bedanya|membedakan)\b'),('belajar',r'\b(?:how can i learn|start learning|cara belajar|mulai belajar)\b'),('arti',r'^(?:what (?:is|does)|explain|define|apa itu|apa yang dimaksud|jelaskan|apakah yang dimaksud)\b')]:
    if re.search(regex,q,re.I):return label
 return 'lain'
def prompts():
 yield from reviewed("task")
 for r in json.load((data/'code.json').open()):
    yield 'CodeAlpaca','coding',r['instruction']
 for r in parquet('gsm',['question'],10000):yield 'GSM8K','hitung',r['question']
 for r in parquet('oasst',['role','text','lang','deleted','review_result'],100000):
    if r['role']=='prompter' and r['lang'] in ('en','id') and not r['deleted'] and r['review_result']:
        yield 'OASST1',labels(r['text']),r['text']
 for name,field in [('intisari','messages'),('tegar','conversations')]:
    for r in read(scratch/(name+'.jsonl')):
        for m in r.get(field,[]):
            if m['role']=='user':yield name,labels(m['content']),m['content']
 for r in read(scratch/'2_train_split.jsonl'):
    for line in r['dialogue'].splitlines():yield 'dialog','lain',line.partition(':')[2]
 for q,a in json.load((scratch/'aya-id.json').open()):yield 'Aya',labels(q),q
 for r in read(scratch/'id-ID.jsonl'):
    if r['partition']=='train':yield 'MASSIVE','lain',r['utt']
 for r in read(opus):
    for m in r['messages']:
        if m['role']=='user':yield 'Opus',labels(m['content']),m['content']
 for name,label in [('summ','ringkas'),('rewrite','tulis')]:
    for r in parquet(name,['messages'],20000):
        if r['messages'][0]['role']=='system':yield 'SmolTalk-'+name,label,r['messages'][0]['content']
def reading():
 yield from reviewed("passage")
 for name in ('summ','rewrite'):
    for r in parquet(name,['messages'],18000):
        m=r['messages']
        if len(m)>=3 and m[1]['role']=='user' and m[2]['role']=='assistant':yield 'SmolTalk-'+name,m[1]['content'],m[2]['content']
 for r in parquet('edu',['text'],15000):
    lines=[l.strip() for l in r['text'].splitlines() if l.strip()]
    if len(lines)>1 and 12<=len(lines[0])<105:yield 'FineWeb-Edu',' '.join(lines[1:]),lines[0]
 for story in (data/'story.txt').read_text(errors='ignore').split('<|endoftext|>')[:-1]:
    parts=re.split(r'(?<=[.!?])\s+',story.strip())
    if len(parts)>=5:yield 'TinyStories',' '.join(parts[:-1]),parts[-1]
def write(name,source):
 seen=set();c=Counter();total=Counter()
 with (data/(name+'.jsonl')).open('w') as f:
    for src,x,y in source:
        total[src]+=1
        s=y if name=='task' else x
        if not 5<=len(s)<=(480 if name=='task' else 5200) or not y or len(y)>4000:continue
        if re.search(r'@|https?://|\d{8}|\b(?:password|apikey|api key|porn|exploit|malware|ransomware|phishing|hacking|bypass|payload|nude|sex|weapon)\b',s,re.I):continue
        key=re.sub('[^a-z0-9]','',s.lower())
        if len(key)<5 or key in seen:continue
        seen.add(key);c[src]+=1
        f.write(json.dumps([src,x,y])+'\n')
 print(name,'scanned',dict(total),'kept',dict(c),flush=True)
write('task',prompts())
write('passage',reading())
