"""Probe a running localhost Fadhips API using its own Medium routing."""
from holdout31 import cases
from urllib.request import Request,urlopen
import sys,json,re
from pathlib import Path
base='http://127.0.0.1:'+str(int(sys.argv[1]))+'/v1/chat/completions'
key=Path(sys.argv[2]).read_text().strip()
total=0
for group,q,pattern in cases:
    payload={'model':'fadhips-medium','messages':[{'role':'user','content':q}]}
    req=Request(base,json.dumps(payload).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+key})
    result=json.load(urlopen(req,timeout=140))
    assert 'Ollama lokal' in result['fadhips_source']
    a=result['choices'][0]['message']['content']
    ok=bool(re.search(pattern,a,re.I|re.S))
    print(q,repr(a[:100]),ok,flush=True)
    total+=ok
print(total,len(cases))
