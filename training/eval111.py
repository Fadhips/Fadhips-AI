"""Evaluasi 1.11 dengan pemeriksaan kebocoran prompt latihan."""
from uji_bobot20 import run,ROOT,torch
import argparse,json
from pathlib import Path

def extend(sets,all_rows,bpe):
    from latih111 import tambahan
    data=json.loads((ROOT.parent/'model/materi.json').read_text())
    sets['materi']={f'permisi bisa terangkan {k} sebentar':a.split('. ')[0].rstrip('.')+'.' for k,(a,_) in data.items()}
    from variasi111 import tambahan_panjang
    sets['pendek']={f'{k} itu apa sih kak':a.split('. ')[0].rstrip('.')+'.' for k,(a,_) in data.items()}
    all_rows+=list(tambahan(bpe).values())+list(tambahan_panjang(bpe).values())

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    torch.set_num_threads(1)
    args.out.write_text(json.dumps(run(args.folder,extend),ensure_ascii=False,indent=2)+'\n')
