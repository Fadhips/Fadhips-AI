"""Contoh permintaan gambar ke server lokal Fadhips AI v1.3."""
import json, os, base64
from pathlib import Path
from urllib.request import Request, urlopen
home=Path(os.getenv('FADHIPS_HOME', Path.home()/'.config'/'fadhips-ai'))
key=os.getenv('FADHIPS_API_KEY') or (home/'api.key').read_text().strip()
url='http://127.0.0.1:'+os.getenv('FADHIPS_PORT','8787')+'/v1/images/generations'
data={'model':'fadhips-diffusion','prompt':'mobil merah di kota senja','size':'512x512','seed':42}
req=Request(url,data=json.dumps(data).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
with urlopen(req,timeout=30) as response:
    image=base64.b64decode(json.load(response)['data'][0]['b64_json'])
path=Path('mobil-42.png')
with path.open('xb') as f:
    f.write(image)
print(path.resolve())
