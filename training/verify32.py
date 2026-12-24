"""Validate separation, report isolated behavior and compare two saved runs."""
from latih32 import *
from eval31 import key
from panel32 import panel
import hashlib
panel_data=json.loads((folder/'panel.json').read_text())
assert [list(row) for row in panel(1983275631)]==panel_data
keys={key(q) for g,q,a in records()}
for q in (root/'data.txt').read_text().splitlines():
    keys.add(key(q.split('|')[0]))
for g,name,q in panel_data:
    assert key(q) not in keys
print('non-overlap',len(panel_data))
for f in ('pre','post'):
    rows=[json.loads(line) for line in (folder/f).read_text().splitlines()]
    assert len(rows)==len(panel_data)
    assert all(r[:2]==p[:2] and r[2].endswith(p[2]) for r,p in zip(rows,panel_data))
    print(f,Counter(r[0] for r in rows if r[-1]),sum(r[-1] for r in rows))
