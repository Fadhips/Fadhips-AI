import json,base64,os,sys,urllib.request,urllib.error
from pathlib import Path
if len(sys.argv)<2:sys.exit('python3 contoh_api.py "deskripsi" [foto1.png ...]')
key=(Path.home()/'.config/fadhips-foto/api.key').read_text().strip()
port=int(os.getenv('FADHIPS_FOTO_PORT','8790'))
job=dict(prompt=sys.argv[1],size='384x384',model='fadhips-foto',
         references=[base64.b64encode(Path(p).read_bytes()).decode() for p in sys.argv[2:]])
req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/images/generations',
    json.dumps(job).encode(),{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req) as r:
        result=json.load(r)
except urllib.error.HTTPError as e:sys.exit(e.read().decode())
path=Path(f"hasil-{result['seed']}.png")
with path.open('xb') as out:out.write(base64.b64decode(result['data'][0]['b64_json']))
print(path)
