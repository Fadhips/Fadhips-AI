"""Ekspor materi kurasi untuk pemeriksaan jawaban di Asisten otomatis dan Lokal saja."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
def lines(name):
    return [s.split('|') for s in (root/name).read_text().splitlines() if s.strip()]
data=dict(gaul=dict(lines('gaul20.txt')),dialog={})
for tag,answer,*variants in lines('chat20.txt'):
    if tag.startswith(('A','D')):
        data['dialog'][tag]=dict(answer=answer,questions=variants)
data['ultra']={k.replace('_',' '):a for uid,k,a in lines('ultra112.txt')}
data['opus']=lines('opus2.txt')
data['actions']=lines('aksi112.txt')
(root.parent/'model/dialog.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
