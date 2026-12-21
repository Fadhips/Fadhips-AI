"""Jalankan setelah server aktif. Python 3 tanpa paket tambahan."""
import json, os
from pathlib import Path
from urllib.request import Request, urlopen

home=Path(os.getenv('FADHIPS_HOME', Path.home()/'.config'/'fadhips-ai'))
key=os.getenv('FADHIPS_API_KEY') or (home/'api.key').read_text().strip()
url='http://127.0.0.1:'+os.getenv('FADHIPS_PORT','8787')+'/v1/chat/completions'
payload={'model':'fadhips','messages':[{'role':'user','content':'Apa itu Python?'}]}
req=Request(url, data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
with urlopen(req,timeout=20) as response:
    print(json.load(response)['choices'][0]['message']['content'])
