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
test('Asisten otomatis memilih internet per pesan, termasuk pengecualian privasi',()=>{
 const {answer,clean}=require('./engine')
 function decide(q){return web.automatic(q,answer(clean(q),[],'auto'))}
 for(const q of ['Apa itu Gunung Bromo?','harga GPU terbaru','kapan Indonesia merdeka','cuaca Jakarta hari ini','berita teknologi terbaru','siapa presiden indonesia sekarang','carikan informasi tentang Saturnus']){
   assert.ok(decide(q),q)
 }
 for(const q of ['hallo','apa kabar hari ini','apa itu RAM','jam berapa sekarang','apa hobiku','berapa 7 kali 8','siapa kamu','apa itu API key','berapa harga rumah saya','jangan cari berita hari ini','apa itu test@example.org','nomor telepon aku 08123456789','kenapa aku sedih','harga terbaru password=contoh']){
   assert.equal(decide(q),null,q)
 }
 assert.equal(web.automatic('berita terbaru',['catatan','Catatan pribadi']),null)
})
