from playwright.sync_api import sync_playwright
from pathlib import Path
from tempfile import TemporaryDirectory
import sys,shutil
with sync_playwright() as pw,TemporaryDirectory() as tmp:
 b=pw.chromium.launch(executable_path=shutil.which('chromium'))
 p=b.new_page()
 errors=[];calls=[]
 p.on('pageerror',lambda e:errors.append(str(e)))
 p.on('request',lambda r:calls.append(r.url) if r.url.startswith('http') else None)
 from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
 import threading,functools
 http=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(SimpleHTTPRequestHandler,directory=str(Path(sys.argv[1]).resolve().parent)))
 threading.Thread(target=http.serve_forever,daemon=True).start()
 p.goto('http://127.0.0.1:'+str(http.server_port)+'/'+Path(sys.argv[1]).name,timeout=90000)
 print('ready', errors,flush=True)
 calls.clear()
 http.shutdown()
 http.server_close()
 def ask(q):
  p.fill('form textarea',q)
  p.click('#send')
  p.wait_for_selector('#send:enabled')
  t=p.locator('#messages article').last
  print(q,t.inner_text()[:94],flush=True)
  return t
 ask('hallo')
 for i,q in enumerate(['coba buat kode html sederhana','tambahkan css warna biru','tambahin tombol','tambahkan formulir nama']):
  t=ask(q)
  assert 'Model kode · HTML' in t.inner_text()
  code=t.locator('pre').inner_text(timeout=3000)
  assert code.startswith('<!doctype html>') and 'Wikipedia' not in t.inner_text()
  t.get_by_text('Salin kode').click()
  p.wait_for_timeout(150)
  assert 'Tersalin' in t.inner_text() or 'Tekan Ctrl+C' in t.inner_text()
  with p.expect_download() as d:t.get_by_text('Unduh index.html').click()
  assert d.value.suggested_filename=='index.html'
  path=Path(tmp)/('demo%d.html'%i)
  d.value.save_as(path)
  assert path.read_text()==code
  v=b.new_page()
  v.set_content(path.read_text())
  assert v.locator('h1').inner_text()=='Halo, dunia!'
  if i:assert v.locator('h1').evaluate('e=>getComputedStyle(e).color')=='rgb(23, 78, 166)'
  if i==2:
   v.click('button')
   assert 'berhasil' in v.inner_text('p')
  if i==3:
   v.fill('input','Fadhil')
   v.click('button')
   assert 'Halo, Fadhil!' in v.inner_text('p')
  v.close()
 assert '56.' in ask('8 kali 7').inner_text()
 assert '60.' in ask('tambah 4').inner_text()
 ask('beda ram dan ssd')
 assert 'SSD' in ask('yang kedua').inner_text()
 assert 'SSD' in ask('contohnya').inner_text()
 p.select_option('#mode','code')
 assert 'range(1, 12 + 1, 2)' in ask('Buat Python ganjil sampai 12').inner_text()
 assert 'i <= 12' in ask('versi js').inner_text()
 assert 'i = 2' in ask('ubah jadi genap').inner_text()
 assert not errors and not calls,(errors,calls)
 print('PASS')
 b.close()
