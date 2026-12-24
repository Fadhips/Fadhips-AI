"""Fetch the pinned inputs into staging folders, verifying each before use."""
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib,json,sys,tempfile
data,scratch=map(Path,sys.argv[1:])
def verify(p,d):
    with p.open('rb') as f:
        if p.stat().st_size!=d['size'] or hashlib.file_digest(f,'sha256').hexdigest()!=d['sha256']:
            raise ValueError('Checksum salah: '+str(p))
for name,d in json.loads(Path(__file__).with_name('sources28.json').read_text()).items():
    p=(scratch if name.endswith('.jsonl') else data)/name
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        verify(p,d)
        continue
    url='https://huggingface.co/datasets/{dataset}/resolve/{revision}/{path}'.format(**d)
    headers={'Range':'bytes=0-3999999'} if name=='story.txt' else {}
    with tempfile.TemporaryDirectory(dir=p.parent) as tmp:
        part=Path(tmp)/name
        with urlopen(Request(url,headers=headers),timeout=100) as response,part.open('wb') as f:
            left=d['size']
            while left:
                block=response.read(min(1024*1024,left))
                if not block:break
                f.write(block)
                left-=len(block)
        verify(part,d)
        part.rename(p)
    print(name,'OK')
