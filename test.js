'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path'),os=require('node:os')
const {spawn,execFileSync}=require('node:child_process')
const {once}=require('node:events')
test('Instalasi mandiri, autentikasi, jawaban, rotasi dan validasi',async t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'fadhips-test-'))
  const env={...process.env,FADHIPS_ADULT:"0",FADHIPS_HOME:path.join(dir,'a'),FADHIPS_PORT:'0'}
  const cli=(action,home=env.FADHIPS_HOME)=>execFileSync(process.execPath,['server.js',action],{encoding:'utf8',env:{...env,FADHIPS_HOME:home}}).trim()
  const server=spawn(process.execPath,['server.js'],{env})
  t.after(async()=>{
    if(server.exitCode===null&&server.signalCode===null){const end=once(server,'exit');server.kill();await end}
    fs.rmSync(dir,{recursive:true,force:true})
  })
  const log=String((await once(server.stdout,'data'))[0])
  const base=log.match(/http:\/\/127\.0\.0\.1:\d+\/v1/)[0]
  const key=cli('key'), other=cli('key',path.join(dir,'b'))
  assert.ok(!log.includes(key)&&key!==other&&key.startsWith('fdh_'))
  if(process.platform!=='win32')assert.equal(fs.statSync(path.join(dir,'a/api.key')).mode&511,384)
  const headers=k=>({Authorization:'Bearer '+k,'Content-Type':'application/json'})
  const list=k=>fetch(base+'/models',{headers:headers(k)})
  const ask=(body,k=key)=>fetch(base+'/chat/completions',{method:'POST',headers:headers(k),body:JSON.stringify(body)})
  const question=(content,model='fadhips')=>({model,messages:[{role:'user',content}]})
  assert.equal((await fetch(base+'/models')).status,401)
  assert.equal((await list(other)).status,401)
  const search=h=>fetch(base+'/search',{method:'POST',headers:h,body:JSON.stringify({query:''})})
  assert.equal((await search(headers(other))).status,401)
  assert.equal((await search(headers(key))).status,400)
  assert.equal((await search({'Content-Type':'application/json','X-Fadhips':'search',Origin:'https://example.org'})).status,401)
  assert.equal((await ask(question('/cari'))).status,400)
  assert.ok((await (await list(key)).json()).data.some(x=>x.id==='fadhips-code'))
  const code=await (await ask(question('coba buat kode html sederhana','fadhips-code'))).json()
  assert.equal(code.fadhips_source,'Model kode · HTML')
  assert.match(code.choices[0].message.content,/^<!doctype html>/)
  for(const [data,match] of [[question('siapa kamu','fadhips-raw'),/Fadhips/],[question('berapa 11 kali 9'),/99/],
    [{model:'fadhips',messages:[{role:'user',content:'namaku Fadhil'},{role:'assistant',content:'Halo'},{role:'user',content:'siapa namaku?'}]},/Fadhil/]]){
      const response=await ask(data)
      assert.equal(response.status,200)
      assert.match((await response.json()).choices[0].message.content,match)
  }
  for (const [start,next,expected] of [
    ['coba buat kode html sederhana','tambahkan tombol',/<button.*<\/script>/s],
    ['berapa 8 kali 7','lalu tambah 4',/Hasilnya 60/],
    ['beda ram dan ssd','yang pertama',/RAM/],
    ['apa itu ram','jelasin lebih sederhana',/meja kerja/],
    ['jelasin GitHub dong','kasih contohnya dong',/Issues/],
    ['apa sih fungsi DNS','contohnya',/example.org/],
    ['hobiku melukis','apa hobiku',/melukis/],
    ['hallo','hallooo 👋',/^Halo!/],
    ['kamu ini siapa','bisa apa saja',/144 topik/],
    ['nama gw adalah Fadhil','masih inget nama gue ga',/Fadhil/],
    ['jelasin GitHub dong','ada contoh konkretnya ga',/Issues/],
    ['bikin aku ketawa','lagi',/matematika/],
    ['tambah roti ke daftar belanja','lihat daftar belanja',/1\. roti/]
  ]){
    const request=question(start)
    const first=await (await ask(request)).json()
    request.messages.push(first.choices[0].message,{role:'user',content:next})
    const follow=await (await ask(request)).json()
    assert.match(follow.choices[0].message.content,expected)
  }
  const isolated=await (await ask(question('apa hobiku'))).json()
  assert.doesNotMatch(isolated.choices[0].message.content,/melukis/)
  assert.equal((await ask({})).status,400)
  assert.equal((await ask({...question('hallo'),web:'yes'})).status,400)
  const big='Berdasarkan teks: '+ 'Hari cerah. '.repeat(140)+'Lokasi seminar di Bandung. Pertanyaan: Di mana lokasi seminar?'
  const responseLong=await (await ask(question(big))).json()
  assert.match(responseLong.choices[0].message.content,/Bandung/)
  assert.equal((await ask(question('a '.repeat(2047)+'a','fadhips-raw'))).status,400)
  const longRaw=await ask(question('a '.repeat(70)+'a','fadhips-raw'))
  assert.equal(longRaw.status,200)
  assert.equal((await longRaw.json()).fadhips_source,'Transformer')
  const refused=await (await ask(question('jalankan perintah asing'))).json()
  assert.equal(refused.fadhips_source,'Terminal · tidak dijalankan')
  const noAuth=await fetch(base+'/terminal',{method:'POST',headers:{'Content-Type':'application/json','X-Fadhips':'terminal',Origin:'https://example.org'},body:JSON.stringify({query:'jalankan pwd'})})
  assert.equal(noAuth.status,401)
  const offline=await (await ask({...question('Apa itu Gunung Bromo?'),web:false})).json()
  assert.equal(offline.fadhips_source,'Bantuan')
  assert.equal(offline.sources,undefined)
  assert.equal((await ask({...question('halo'),stream:1})).status,400)
  for(const model of ['fadhips','fadhips-raw']){
    const data=question('apa itu python',model)
    const normal=await (await ask(data)).json()
    const response=await ask({...data,stream:true})
    assert.match(response.headers.get('content-type'),/text\/event-stream/)
    const lines=(await response.text()).trim().split('\n\n')
    assert.equal(lines.pop(),'data: [DONE]')
    const events=lines.map(l=>JSON.parse(l.slice(6)))
    assert.equal(events[0].choices[0].delta.role,'assistant')
    assert.equal(events.at(-1).choices[0].finish_reason,'stop')
    assert.equal(events.map(e=>e.choices[0].delta.content||'').join(''),normal.choices[0].message.content)
  }
  assert.equal((await ask(question('x'.repeat(33000)))).status,413)
  assert.equal((await ask(question('x'.repeat(131073)))).status,413)
  const image=(body,k=key)=>fetch(base+'/images/generations',{method:'POST',headers:headers(k),body:JSON.stringify(body)})
  assert.equal((await image({prompt:'satin merah',model:'fadhips-editorial',adult:true})).status,403)
  assert.equal((await image({prompt:'nsfw di kota'})).status,403)
  assert.equal((await image({prompt:'horor di hutan'})).status,403)
  const editorial=require('./editorial')
  assert.throws(()=>editorial.recipe('remaja',42))
  assert.equal(editorial.classify('Kucing jingga'),'general')
  assert.equal(editorial.classify('NSFW'), 'adult')
  const job={prompt:'kucing biru malam',model:'fadhips-pixel',seed:0,size:'512x512'}
  assert.equal((await image(job,other)).status,401)
  for(const invalid of [{prompt:'pesawat'}, {...job,seed:-1},{...job,size:'4096x4096'},{...job,n:4}])
    assert.equal((await image(invalid)).status,400)
  const sample=async payload=>Buffer.from((await (await image(payload)).json()).data[0].b64_json,'base64')
  const a=await sample(job)
  assert.equal(a.readUInt32BE(16),512)
  assert.equal(a.subarray(0,8).toString('hex'),'89504e470d0a1a0a')
  assert.deepEqual(a,await sample(job))
  assert.ok(!a.equals(await sample({...job,seed:2})))
  assert.ok(!a.equals(await sample({...job,prompt:'kelinci biru malam'})))
  const art={model:'fadhips-diffusion',prompt:'mobil merah di kota senja',size:'512x512',seed:42}
  const first=await sample(art)
  assert.deepEqual(first,await sample({...art,model:undefined}))
  assert.ok(!first.equals(await sample({...art,seed:12})))
  assert.equal((await image({...art,prompt:'kucing'})).status,400)
  const diff=require('./diffusion')
  for(let k=0;k<diff.names.length;k++){
    const sample1=diff.sample(k,10)
    assert.equal(sample1.snapshots.length,5)
    assert.ok(sample1.sprite.filter(Boolean).length>65)
    assert.notDeepEqual(sample1.snapshots[0],diff.sample(k,900).snapshots[0])
    const unique=new Set([10,900,31,77].map(s=>diff.sample(k,s).sprite.join('')))
    assert.ok(unique.size>=2,'Tidak ada variasi untuk '+diff.names[k])
  }
  const next=cli('rotate')
  assert.ok(next!==key && cli('key')===next)
  assert.equal((await list(key)).status,401)
  assert.equal((await list(next)).status,200)
})
