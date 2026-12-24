"""Run against the local Node server started with bash Mulai.sh --medium."""
import sys,shutil
from playwright.sync_api import sync_playwright
base='http://127.0.0.1:'+sys.argv[1]
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium'))
    p=b.new_page()
    p.set_default_timeout(150000)
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.on('request',lambda r:errors.append(r.url) if r.url.startswith('http') and not r.url.startswith(base+'/') else None)
    p.goto(base+'/')
    assert p.input_value('#mode')=='medium'
    for mode,q,expected in [('medium','halo','Ollama lokal'),('local','apa itu ram','RAM')]:
        p.select_option('#mode',mode)
        p.fill('form textarea',q)
        p.click('#send')
        p.wait_for_selector('#send:enabled')
        text=p.locator('#messages article').last.inner_text()
        print(mode,text[:130])
        assert expected in text
    assert not errors,errors
    b.close()
