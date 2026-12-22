import os,sys,secrets,threading,json,webbrowser,base64,stat
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from foto import ROOT,generate,references
HOST='127.0.0.1'
PORT=int(os.getenv('FADHIPS_FOTO_PORT','8790'))
ORIGIN=f'http://{HOST}:{PORT}'
store=Path.home()/'.config'/'fadhips-foto'
store.mkdir(parents=True,exist_ok=True,mode=0o700)
file=store/'api.key'
if not file.exists():
    fd=os.open(file,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'w') as out:out.write('foto_'+secrets.token_urlsafe(32))
if file.is_symlink() or (file.stat().st_mode&0o077):sys.exit('Periksa izin api.key. Gunakan chmod 600.')
key=file.read_text().strip()
if len(key)<32:sys.exit('Kunci tidak valid')
studio_token=secrets.token_hex(32)
busy=threading.Lock()

class Service(BaseHTTPRequestHandler):
    def reply(self,code,data,mime='application/json'):
        b=data if isinstance(data,bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(b)))
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.headers.get('Host')!=ORIGIN[7:] or self.path!='/':return self.reply(404,{})
        self.reply(200,(ROOT/'studio.html').read_bytes().replace(b'__STUDIO_TOKEN__',studio_token.encode()),'text/html')
    def do_POST(self):
        if self.headers.get('Host')!=ORIGIN[7:]:return self.reply(403,{})
        browser=self.headers.get('Origin')==ORIGIN and self.headers.get('X-Studio')==studio_token
        auth=secrets.compare_digest(self.headers.get('Authorization','').encode(),('Bearer '+key).encode())
        if not (auth or browser):return self.reply(401,{'error':'API key diperlukan.'})
        if self.path not in ['/v1/images/generations','/check']:return self.reply(404,{})
        if self.headers.get_content_type()!='application/json':return self.reply(415,{})
        if not busy.acquire(False):return self.reply(429,{'error':'Masih memproses permintaan sebelumnya.'})
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=46_000_000:return self.reply(413,{'error':'Ukuran data terlalu besar.'})
            data=json.loads(self.rfile.read(size))
            if not isinstance(data,dict):raise ValueError('Gunakan JSON objek.')
            if self.path=='/check':result={'references':references(data.get('references',[]))[1]}
            else:result=generate(data)
            self.reply(200,result)
        except (ValueError,RuntimeError) as e:self.reply(400,{'error':str(e)[:260]})
        except (OSError,MemoryError):self.reply(500,{'error':'Periksa RAM atau instalasi model.'})
        except Exception as e:self.reply(500,{'error':type(e).__name__+' saat memproses gambar.'})
        finally:busy.release()

if __name__=='__main__':
    with ThreadingHTTPServer((HOST,PORT),Service) as http:
        print(ORIGIN,'\nAPI key tersimpan di',file,flush=True)
        if '--no-browser' not in sys.argv:webbrowser.open(ORIGIN)
        http.serve_forever()
