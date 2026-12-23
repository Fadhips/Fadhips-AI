"""Check greedy token generation using the actual JS implementation, without executing output."""
from kode23 import pairs,sys,json,Path
import subprocess
root=Path(__file__).resolve().parent.parent
cases=list(pairs())
code="""const {decodeCode}=require('./engine');console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0,'utf8')).map(decodeCode)))"""
result=json.loads(subprocess.check_output(['node','-e',code],cwd=root,input=json.dumps([k for k,_ in cases]).encode()))
totals={'train':[0,0],'held':[0,0]}
for (keys,target),out in zip(cases,result,strict=True):
    split='held' if ('html' in keys and 'produk' in keys and keys[2] in ['merah','jingga']) or ('javascript' in keys and '12' in keys and 'nol' not in keys) else 'train'
    totals[split][1]+=1
    totals[split][0]+=target==out
    if target!=out: print(keys,repr(out[:80]))
print(totals)
if any(a!=b for a,b in totals.values()):sys.exit(1)
