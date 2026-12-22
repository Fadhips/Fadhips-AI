'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const web=require('./web')
test('Kueri dan sumber tidak tepercaya',()=>{
 for(const q of ['', 'x'.repeat(251),'fdh_'+'x'.repeat(43),'api key=abcdef'])assert.throws(()=>web.query(q))
 for(const url of ['javascript:alert(1)','data:text/html,x','https://u:p@example.org'])assert.equal(web.safeLink(url),null)
 const hits=web.parseResults('<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2F">Satu &amp; dua</a><a class="result__snippet" href="#"><b>Info</b> gunung</a>')
 assert.deepEqual(hits,[{title:'Satu & dua',snippet:'Info gunung',url:'https://example.org/',provider:'DuckDuckGo'}])
})
test('Kutipan terkait, batas penyedia, dan cadangan Wikipedia',async t=>{
 const calls=[]
 t.mock.method(globalThis,'fetch',async url=>{
   calls.push(new URL(url).hostname)
   if(calls.at(-1)==='html.duckduckgo.com')throw Error()
   return new Response(JSON.stringify({query:{pages:[
     {pageid:1,title:'Kereta',index:2,extract:'Kereta lama beroperasi di Jawa.'},
     {pageid:2,title:'Gunung Bromo',index:1,extract:'Gunung Bromo berada di Jawa Timur. Ketinggian gunung ini mencapai 2.614 meter.'}
   ]}}))
 })
 const local=await web.search('Berapa ketinggian Gunung Bromo?')
 assert.deepEqual(calls,['id.wikipedia.org'])
 assert.match(local.answer,/2.614/)
 assert.equal(local.sources.length,1)
 const wide=await web.search('Gunung Bromo',true)
 assert.match(wide.note,/Wikipedia/)
 assert.equal(calls.at(-1),'html.duckduckgo.com')
 await assert.rejects(web.search('xyz987654'),/Tidak ada hasil/)
})
