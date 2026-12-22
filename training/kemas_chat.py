"""Sinkronkan pengenal topik dan jawaban Asisten lokal ke demo mandiri."""
from pathlib import Path
root=Path(__file__).resolve().parent.parent
engine=(root/'engine.js').read_text()
p=root/'demo/Fadhips.html'
s=p.read_text()
def section(src,a,b):
    return src[src.index(a):src.index(b,src.index(a))]
for a,b in [('const [terms,...encoded]','const clean='),('const examples=', 'module.exports')]:
    chunk=section(engine,a,b)
    for name in ('topik','materi','intent','parafrasa'):
        chunk=chunk.replace("require('./model/"+name+".json')",(root/'model'/(name+'.json')).read_text().strip())
    chunk=chunk.replace(" const specific=specificRequest(q,history)"," if(notes.has(q))return [notes.get(q),'Catatan pribadi']\n const specific=specificRequest(q,history)")
    chunk=chunk.replace('generate(q,onChunk)','generate(q)')
    end='const $=s=>document.querySelector(s),side' if b=='const clean=' else 'function select(c)'
    s=s.replace(section(s,a,end),chunk)
p.write_text(s)
