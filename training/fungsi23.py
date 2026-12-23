"""Execute only byte-for-byte reviewed, bounded arithmetic and loop outputs."""
from pathlib import Path
import json,subprocess,sys
from kode23 import pairs
root=Path(__file__).resolve().parent.parent
ref={tuple(k):s for k,s in pairs()}
checks={}
for lang in ('python','javascript'):
    for op,n in [('tambah',9),('kurang',3),('kali',18),('bagi',2)]:
        checks[f'tolong bikin fungsi {op} dalam {lang}']=((lang,op),[n])
    for mode,start,step in [('genap',2,2),('ganjil',1,2),('loop',1,1)]:
        checks[f'buatkan program {lang} {mode} sampai 12']=((lang,mode,'12'),list(range(start,13,step)))
script="""const {answer}=require('./engine');console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0,'utf8')).map(q=>answer(q,[],'auto'))))"""
answers=json.loads(subprocess.check_output(['node','-e',script],input=json.dumps(list(checks)).encode(),cwd=root))
for (q,(keys,expected)),(body,src,_) in zip(checks.items(),answers,strict=True):
    if body!=ref[keys] or not src.startswith('Model kode'):raise ValueError(q)
    cmd=[sys.executable,'-I','-S','-c',body] if keys[0]=='python' else ['node','-e',body]
    got=subprocess.check_output(cmd,timeout=4,text=True).split()
    assert list(map(float,got))==expected,q
print('Perilaku program OK',len(checks))
