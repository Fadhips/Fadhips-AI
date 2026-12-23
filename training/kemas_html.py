"""Sync tokenizer, weights and inference code with the self-contained HTML page."""
from pathlib import Path
root=Path(__file__).resolve().parent.parent
page=root/'demo/Fadhips.html'
s=page.read_text()
engine=(root/'engine.js').read_text()
start=s.index('const packed=')
db=s.index(', db=',start)
s=s[:start]+'const packed='+(root/'model/weights.json').read_text().strip()+', pairs='+(root/'model/pairs.json').read_text().strip()+s[db:]
a,b='const W={}, bytes=', 'function classify(name,x)'
s=s[:s.index(a)]+engine[engine.index(a):engine.index('const [terms,...encoded]')]+s[s.index(b):]
page.write_text(s)
