"""Prepare only approved, hash-pinned task IDs. Never load MBPP test code."""
import hashlib,json,sys,re
from pathlib import Path
import pyarrow.parquet as pq
d=Path(sys.argv[1])
def check(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
check(d/'mb.parquet','d95f8ad6d2fff08fe4826122d6e3e31f75716825d0c5c340d297aca5e9e0de0e')
code=Path(sys.argv[2])
check(code,'58d136bb7ea8e4b7c5b6ef08831da905d0abfafeb56f8fa519083089dd6a210e')
ids={624:'kapital',629:'genap',635:'urut',798:'total'}
approved={}
for row in pq.read_table(d/'mb.parquet',columns=['task_id','prompt']).to_pylist():
    if row['task_id'] in ids:approved[ids[row['task_id']]]=[row['prompt']]
for r in json.load(code.open()):
    if r['instruction'] in ('Add two numbers using Python.','How would you create a function in Python to add two numbers?','Suggest a valid Python code to add two numbers'):
        approved.setdefault('tambah',[]).append(r['instruction'])
assert len(approved)==5 and len(approved['tambah'])==3
assert all(re.fullmatch('[a-zA-Z0-9 .?]+',q) for qs in approved.values() for q in qs)
(d/'approved.json').write_text(json.dumps(approved))
