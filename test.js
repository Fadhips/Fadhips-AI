'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path'),os=require('node:os')
const {spawn,execFileSync}=require('node:child_process')
const {once}=require('node:events')
test('Instalasi mandiri, autentikasi, jawaban, rotasi dan validasi',async t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'fadhips-test-'))
  const env={...process.env,FADHIPS_HOME:path.join(dir,'a'),FADHIPS_PORT:'0'}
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
  assert.equal((await (await list(key)).json()).data.length,2)
  for(const [data,match] of [[question('siapa kamu','fadhips-raw'),/Fadhips/],[question('berapa 11 kali 9'),/99/],
    [{model:'fadhips',messages:[{role:'user',content:'namaku Fadhil'},{role:'assistant',content:'Halo'},{role:'user',content:'siapa namaku?'}]},/Fadhil/]]){
      const response=await ask(data)
      assert.equal(response.status,200)
      assert.match((await response.json()).choices[0].message.content,match)
  }
  assert.equal((await ask({})).status,400)
  assert.equal((await ask({...question('halo'),stream:true})).status,400)
  assert.equal((await ask(question('x'.repeat(33000)))).status,413)
  const next=cli('rotate')
  assert.ok(next!==key && cli('key')===next)
  assert.equal((await list(key)).status,401)
  assert.equal((await list(next)).status,200)
})
