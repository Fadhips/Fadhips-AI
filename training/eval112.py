"""Uji bobot mentah dengan prompt di luar kumpulan latihan."""
from eval111 import extend
from uji_bobot20 import run,torch
from latih112 import data112,materi
from pathlib import Path
import sys,json

def extra(sets,all_rows,bpe):
    extend(sets,all_rows,bpe)
    from aksi112 import actions,plans
    all_rows.extend(actions(bpe).values())
    sets['aksi']={'mohon jalankan '+q:cmd for label,cmd,*phrases in plans() for q in phrases}
    all_rows.extend(data112(bpe).values())
    for label,pattern in [('ultra_a','kak apa itu {} ya'),('ultra_b','bisa jelasin {} sebentar'),('ultra_c','{} itu apa sih kak')]:
        sets[label]={pattern.format(k):a for uid,k,a in materi()}

if __name__=='__main__':
    torch.set_num_threads(1)
    Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),extra),ensure_ascii=False,indent=2)+'\n')
