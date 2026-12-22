from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,hashlib,json,time,os
ROOT=Path(__file__).resolve().parent
MODEL=Path(os.environ.get('FADHIPS_MODEL',ROOT/'sd-turbo'))
meta=json.loads((ROOT/'manifest.json').read_text())
def valid(p,size,sha,oid):
    if not p.is_file() or p.stat().st_size!=size:return False
    with p.open('rb') as src:
        if sha:return hashlib.file_digest(src,'sha256').hexdigest()==sha
        return hashlib.sha1(b'blob '+str(size).encode()+b'\0'+src.read()).hexdigest()==oid
def get(name):
    size,sha,oid=meta['files'][name]
    p=MODEL/name
    if valid(p,size,sha,oid):return
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.part')
    if tmp.exists() and tmp.stat().st_size>=size and not valid(tmp,size,sha,oid):
        tmp.write_bytes(b'')
    while not tmp.exists() or tmp.stat().st_size<size:
        start=tmp.stat().st_size if tmp.exists() else 0
        end=min(start+16*1024**2,size)-1
        for attempt in range(5):
            try:
                revision=meta['revision'] if attempt%2==0 else 'main'
                url=f'https://huggingface.co/stabilityai/sd-turbo/resolve/{revision}/{name}'
                headers={'Range':f'bytes={start}-{end}'} if sha else {}
                with requests.get(url,headers=headers,timeout=(10,75),stream=True) as r:
                    r.raise_for_status()
                    if r.status_code==206:
                        assert r.headers['Content-Range']==f'bytes {start}-{end}/{size}'
                    elif start!=0: raise ValueError('Server tidak menerima Range')
                    with tmp.open('ab') as dest:
                        for chunk in r.iter_content(256*1024):dest.write(chunk)
                    if tmp.stat().st_size<=start:raise ValueError('Unduhan kosong')
                break
            except Exception as e:
                if tmp.exists() and tmp.stat().st_size>start:break
                if attempt==4:raise RuntimeError(name+' gagal, jalankan ulang unduh.py') from e
                time.sleep(attempt+1)
        if size>10000000:print(name,tmp.stat().st_size//1048576,'MiB',flush=True)
    if not valid(tmp,size,sha,oid):raise ValueError('Checksum tidak sesuai: '+name)
    tmp.replace(p)
    print('OK',name,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:list(pool.map(get,meta['files']))
