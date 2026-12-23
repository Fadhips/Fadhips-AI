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
test('Topik singkat, pertanyaan rinci dan data pribadi di mode otomatis',()=>{
 const {answer,clean}=require('./engine')
 function route(q){return web.automatic(q,answer(clean(q),[],'auto'))}
 for(const q of ['Galaksi Andromeda','lubang hitam','asal usul batik','cara instal Python di Linux Mint','sebutkan manfaat fotosintesis','hukum Archimedes','ChatGPT'])assert.equal(route(q),q)
 assert.equal(route('tolong kasih tahu aku tentang danau toba'),'danau toba')
 assert.equal(route('aku ingin tahu tentang aurora'),'aurora')
 for(const q of ['iya','oke','hmm','123','nama lengkap Budi','catatan belanja','token rahasia xyz','alamat rumah Fadhil','aku ingin cerita','berapa parameter kamu','API key=abc','tes','gimana caranya','tanpa internet galaksi andromeda','nomor rekening 112233','chat lokal saja'])assert.equal(route(q),null,q)
})
test('Koneksi terputus, layanan gagal, dan hasil kosong dibedakan',async t=>{
 const fetch=t.mock.method(globalThis,'fetch',async()=>{throw new TypeError('fetch failed',{cause:{code:'ENETUNREACH'}})})
 await assert.rejects(web.search('Borobudur',true),/Internet tidak terjangkau/)
 fetch.mock.mockImplementation(async()=>new Response('',{status:503}))
 await assert.rejects(web.search('Borobudur',true),/penyedia/)
 fetch.mock.mockImplementation(async()=>new Response('{}'))
 await assert.rejects(web.search('Borobudur',true),/Tidak ada hasil/)
})
test('Konteks lokal mengikuti topik terakhir',()=>{
 const {answer}=require('./engine')
 const history=[]
 for(const [q,re] of [['apa itu ram',/RAM/],['jelasin lebih sederhana',/meja/],['apa itu cpu',/CPU/],['bedanya sama gpu',/GPU/],['versi singkat',/GPU/],['berapa parameter fadhips',/5\.228\.400/]]){
   const result=answer(q,history,'auto')
   assert.match(result[0],re)
   assert.equal(web.automatic(q,result),null)
   history.unshift({q,answer:result[0],topic:result[2]})
 }
})
test('Tanggal relatif dan tindak lanjut melewati batas hari, tahun dan zona',()=>{
 const {contextTurn,calendarRequest}=require('./engine')
 const now=new Date('2026-12-23T04:01:26Z')
 const cal=contextTurn('besok hari apa',[],now,'Asia/Jakarta')
 assert.match(cal[0],/Kamis, 24 Desember 2026/)
 assert.equal(web.automatic('besok hari apa',cal),null)
 const history=[{q:'besok hari apa',answer:cal[0]}]
 for(const q of ['cari di internet','tolong cek di web','cari lagi','sumbernya?']){
   assert.equal(web.automatic(q,contextTurn(q,history,now,'Asia/Jakarta')),'kalender 24 Desember 2026 hari apa')
 }
 assert.match(calendarRequest('lusa tanggal berapa',new Date('2024-02-27T10:00Z'),'UTC').text,/29 Februari 2024/)
 const end=new Date('2026-12-31T16:30Z')
 assert.match(calendarRequest('hari apa besok di Bali',end).text,/2 Januari 2027/)
 assert.match(calendarRequest('besok hari apa di Jakarta',end).text,/1 Januari 2027/)
 assert.match(contextTurn('kalau lusa',history,now,'Asia/Jakarta')[0],/25 Desember/)
})
test('Riwayat web, pindah topik, perintah ambigu dan privasi',()=>{
 const {answer,clean}=require('./engine')
 function decide(q,h){return web.automatic(q,answer(clean(q),h,'auto'))}
 const chat=[{q:'apa itu Universitas Sebelas April',web:{sources:[{}]},answer:'Teks dari situs lain'}]
 assert.equal(decide('di mana lokasinya?',chat),'lokasi Universitas Sebelas April')
 chat.unshift({q:'di mana lokasinya?'})
 assert.equal(decide('cari di internet',chat),'lokasi Universitas Sebelas April')
 chat.unshift({q:'apa itu Gunung Bromo'})
 assert.equal(decide('cari di internet',chat),'apa itu Gunung Bromo')
 assert.equal(decide('kalau besok?',[{q:'cuaca Jakarta hari ini'}]),'cuaca jakarta besok')
 for(const h of [[],[{q:'namaku Agus'}],[{q:'apa itu sekolahku'}],[{q:'apa itu RAM',mode:'local'}],[{q:'apa itu rahasia',source:'Catatan pribadi'}],[{q:'apa itu x@y.com'}],[{q:'ringkas teks: nilai pribadi'}],[{q:'jalankan pwd'}]])assert.equal(decide('cari di internet',h),null)
 assert.equal(answer('ulangi jawaban tadi',[chat[2]],'auto')[0],'Teks dari situs lain')
 assert.match(answer('tadi aku tanya apa',chat,'auto')[0],/Gunung Bromo/)
})

test('Lokasi mengikuti nama kampus lengkap',()=>{
 const q='lokasi universitas sebelas april'
 const sources=web.ranked(q,[
   {title:'Universitas Sebelas Maret',snippet:'Universitas Sebelas Maret berada di Surakarta.'},
   {title:'Perguruan Tinggi Sebelas April',snippet:'Universitas Sebelas April adalah kampus swasta. Kampus ini terletak di Sumedang.'}
 ])
 assert.equal(sources.length,1)
 assert.match(web.quote(q,sources),/Sumedang/)
})
