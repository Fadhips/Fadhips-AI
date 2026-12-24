"""Check the local Ollama import with the model installed from Modelfile."""
from urllib.request import Request,urlopen
import json
name='fadhips-medium:3.0'
def request(path,**body):
    req=Request('http://127.0.0.1:11434/api/'+path,json.dumps(dict(model=name,**body)).encode(),{'Content-Type':'application/json'})
    return json.load(urlopen(req,timeout=300))
info=request('show')['model_info']
print({k:v for k,v in info.items() if k.endswith(('context_length','block_count','parameter_count','vocab_size'))})
assert info['llama.context_length']==8192 and info['llama.block_count']==8
for q in ['halo','siapa kamu','apa itu ram','apa itu python','apa itu cpu','menurutmu apa itu ram','buat kode python halo']:
    r=request('generate',prompt=q,stream=False,options=dict(num_ctx=8192,num_predict=48,temperature=0))
    print(q,repr(r['response'][:100]),r.get('prompt_eval_count'))
r=request('generate',prompt=' a'*8189,raw=True,truncate=False,stream=False,options=dict(num_ctx=8192,num_predict=1))
print('long input',r['prompt_eval_count'],'output',r['eval_count'])
assert r['prompt_eval_count']>=8190
