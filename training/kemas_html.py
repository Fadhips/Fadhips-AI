from pathlib import Path
import json
root=Path(__file__).resolve().parent.parent
page=root/'demo/Fadhips.html'
s=page.read_text()
start=s.index('const packed=')+len('const packed=')
_,end=json.JSONDecoder().raw_decode(s,start)
page.write_text(s[:start]+(root/'model/weights.json').read_text().strip()+s[end:])
