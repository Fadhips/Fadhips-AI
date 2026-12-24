'use strict'
const test=require('node:test')
const assert=require('node:assert/strict')
const medium=require('../medium')
test('Hanya teks terbaru masuk Ollama lokal dan tidak ada pengalihan',async t=>{
 const original=global.fetch
 t.after(()=>{global.fetch=original})
 let called=0
 global.fetch=async(url,options)=>{
   called++
   assert.equal(url,'http://127.0.0.1:11434/api/generate')
   assert.equal(options.redirect,'error')
   const body=JSON.parse(options.body)
   assert.equal(body.prompt,'halo')
   assert.equal(body.options.num_ctx,8192)
   assert.equal(body.model,'fadhips-medium:3.0')
   assert.ok(!options.body.includes('rahasia'))
   return {ok:true,json:async()=>({response:'Halo!'})}
 }
 assert.equal(await medium([{content:'rahasia'},{content:'halo'}]),'Halo!')
 assert.equal(called,1)
 global.fetch=async()=>{throw Error('private')}
 await assert.rejects(medium([{content:'tes'}]),/Ollama/)
})
