from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=root/'demo/Fadhips.html'
s=p.read_text()
start='/*PIXEL_BEGIN*/'
end='/*PIXEL_END*/'
js=(root/'pixel.js').read_text().replace("require('./model/pixel.json')",(root/'model/pixel.json').read_text())
js=js.replace("require('./diffusion')","Diffusion")
diff=(root/'diffusion.js').read_text().replace("require('./model/diffusion.json')",(root/'model/diffusion.json').read_text())
js=diff+'\n'+js
import base64
art=(root/'editorial-ui.js').read_text().replace('/*ATLAS*/',base64.b64encode((root/'assets/editorial.png').read_bytes()).decode())
js+='\n'+(root/'editorial.js').read_text()+'\n'+art
p.write_text(s[:s.index(start)+len(start)]+'\n'+js+'\n'+(root/'studio.js').read_text()+'\n'+s[s.index(end):])
