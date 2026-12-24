"""Exercise the standalone app in a disposable origin with persistent notes enabled."""
from playwright.sync_api import sync_playwright
from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
import sys,shutil,threading,functools
src=Path(sys.argv[1]).resolve()
http=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(SimpleHTTPRequestHandler,directory=str(src.parent)))
threading.Thread(target=http.serve_forever,daemon=True).start()
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path=shutil.which('chromium'))
 p=b.new_page()
 p.set_default_timeout(90000)
 errors=[];calls=[]
 p.on('pageerror',lambda e:errors.append(str(e)))
 p.on('request',lambda r:calls.append(r.url) if r.url.startswith('http') and not r.url.startswith('http://127.0.0.1:') else None)
 p.goto('http://127.0.0.1:'+str(http.server_port)+'/'+src.name)
 def ask(q):
  p.fill('form textarea',q)
  p.click('#send')
  p.wait_for_selector('#send:enabled')
  t=p.locator('#messages article').last
  print(q,t.inner_text()[:84],flush=True)
  return t
 p.click('#teach')
 p.fill('#q','materi belajarku')
 p.fill('#a','latihan penjumlahan')
 p.check('#remember')
 p.click('#save')
 p.reload()
 assert 'latihan penjumlahan' in ask('materi belajarku').inner_text()
 p.click('#teach')
 p.once('dialog',lambda d:d.accept())
 p.click('#forget')
 assert p.evaluate("localStorage.getItem('fadhips.notes.v1')") is None
 assert '31.' in ask('hitung (8 + 4) * 3 - 5').inner_text()
 t=ask('coba buat kode html sederhana')
 assert '<!doctype html>' in t.inner_text()
 t=ask('tambahkan css warna biru')
 assert '#174ea6' in t.inner_text()
 t=ask('tambahin tombol')
 t.get_by_text('Pratinjau').click()
 frame=p.frame_locator('iframe')
 assert frame.locator('h1').evaluate('e=>getComputedStyle(e).color')=='rgb(23, 78, 166)'
 frame.locator('button').click()
 assert 'berhasil' in frame.locator('p').inner_text()
 assert p.locator('iframe').get_attribute('sandbox')=='allow-scripts'
 p.click('#close')
 t.locator('summary').first.click()
 for filename in ['index.html','style.css','app.js']:
    with p.expect_download() as d:t.get_by_role('button',name=filename,exact=True).click()
    assert d.value.suggested_filename==filename
    assert d.value.path().stat().st_size>20
 assert 'Nina' in ask('Rangkum: Nina juara lomba. Acara di Bogor.').inner_text()
 assert 'Nina' in ask('Siapa juaranya?').inner_text()
 assert 'Bogor' in ask('Di mana acaranya?').inner_text()
 assert '24' in ask('Ada 4 dus masing-masing berisi 6 pensil, berapa totalnya?').inner_text()
 p.select_option('#mode','code')
 assert 'COUNT(*)' in ask('buat SQL hitung jumlah siswa').inner_text()
 assert 'function tambah' in ask('buat fungsi tambah PHP').inner_text()
 assert 'number' in ask('buat fungsi kali TypeScript').inner_text()
 assert not errors and not calls,(errors,calls)
 print('PASS')
 b.close()
http.shutdown()
