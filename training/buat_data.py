"""Buat korpus tambahan deterministik dan periksa jawaban dengan operator Python."""
import operator
from pathlib import Path
root = Path(__file__).resolve().parent
ops = [('tambah',operator.add),('kurang',operator.sub),('kali',operator.mul),('modulo',operator.mod)]
rows = {}
for name, op in ops:
    for x in range(50):
        for y in range(1,51):
            rows[f'berapa {x} {name} {y}'] = f'Hasilnya {op(x,y)}.'
for line in (root/'data.txt').read_text().splitlines()+(root/'uji.txt').read_text().splitlines():
    q,a=line.split('|',1)
    if q in rows:
        assert rows.pop(q)==a
for x in range(100):
    rows[f'berapa kuadrat {x}']=f'Hasilnya {x*x}.'
(root/'angka.txt').write_text(''.join(f'{q}|{a}\n' for q,a in rows.items()))
print(len(rows))
