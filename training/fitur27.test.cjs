const {test}=require('node:test')
const assert=require('node:assert/strict')
const {answer,clean}=require('../engine')
const web=require('../web')
const ask=(q,h=[])=>answer(clean(q),h,'auto',undefined,q)
test('Koreksi dan rujukan sampai 50 giliran',()=>{
 const h=[{q:'bukan dina tapi nisa'},{q:'namaku dina'}]
 assert.match(ask('siapa namaku',h)[0],/Nisa/)
 const rows=Array.from({length:49},()=>({q:'oke'}))
 const previous={q:'beda ram dan ssd'}
 assert.match(ask('yg kedua dong',[previous])[0],/SSD/)
 assert.match(ask('balik ke ram tadi contohnya',[...rows,previous])[0],/RAM/)
 assert.match(ask('siapa namaku',[...rows,{q:'namaku dina'}])[0],/Dina/)
 assert.doesNotMatch(ask('siapa namaku',[...rows,...rows,{q:'namaku dina'}])[0],/Dina/)
 assert.match(ask('aku belum ngerti nih',[{q:'apa itu ram'}])[0],/meja kerja/)
})
test('Logika, belanja dan prioritas operator',()=>{
 for(const [q,match] of [['hitung (8+4)*3-5',/Hasilnya 31/],['8 + 4 * 3',/Hasilnya 20/],['1 / (2-2)',/nol/],['beli 3 buku 5000 satunya bayar 20000 berapa kembalian',/5\.000/],['Ani lebih tinggi dari Budi dan Budi lebih tinggi dari Cici siapa paling tinggi',/ani paling tinggi/],['Ani lebih besar dari Dedi dan Dedi lebih besar dari Ani siapa paling besar',/bertentangan/]])assert.match(ask(q)[0],match,q)
})
test('Edit tidak mengirim program ke internet',()=>{
 for(const [q,match] of [['perbaiki Python: pritn(42)',/print\(42\)/],['ubah HTML ganti "Halo" jadi "Hai": <h1>Halo</h1>',/<h1>Hai/],['perbaiki JavaScript: consle.log("berita hari ini")',/console.log/]]){
   const r=ask(q);assert.match(r[0],match);assert.equal(web.automatic(q,r),null)
 }
})
test('Tahun berbeda ditandai dan kutipan duplikat diabaikan',()=>{
 const a={title:'Museum',snippet:'Museum di kota itu dibuka untuk pengunjung pada 1990.'}
 const b={title:'Kota',snippet:'Catatan resmi menyebut pendirian museum pada tahun 1985.'}
 const r=web.digest('kapan museum dibuka',[a,a,b])
 assert.match(r.summary,/\[1\]/);assert.doesNotMatch(r.summary,/\[2\]/);assert.match(r.summary,/\[3\]/);assert.match(r.warning,/berbeda/)
})
test('Cek klaim matematika tanpa menjalankan ekspresi sebagai kode',()=>{
 assert.match(ask('2+3*4=20')[0],/belum tepat.*Hasilnya 14/s)
 assert.match(ask('(2+3)*4=20')[0],/^Benar/)
})
