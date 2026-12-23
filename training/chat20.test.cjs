const {test}=require('node:test')
const assert=require('node:assert/strict')
const {answer,clean}=require('../engine')
const web=require('../web')
test('Percakapan dan arti istilah di mode otomatis',()=>{
  for(const [q,match] of [
    ['Apa arti gws?',/semoga lekas sembuh/i],
    ['kak apa arti baper sih',/bawa perasaan/i],
    ['PSSI didirikan kapan',/1930/],
    ['aku ingin cerita',/terjadi/],
    ['apa itu prolog',/pembuka/],
    ['tolong bantu pr mtk aku',/matematika/],
    ['udah makan belum',/tidak makan/],
    ['apa itu n_vocab',/kosakata/]
  ]){
    const result=answer(clean(q),[],'auto')
    assert.match(result[0],match,q)
    assert.equal(web.automatic(q,result),null)
  }
  assert.doesNotMatch(answer('aku gabut',[],'auto')[0],/^Artinya/)
  assert.doesNotMatch(answer('jangan cek email saya',[],'auto')[0],/^Artinya/)
})
test('Arsitektur 2.0 dan kesamaan bobot demo mandiri',()=>{
  const packed=require('../model/weights.json')
  const params=Object.values(packed).reduce((n,s)=>n+Buffer.byteLength(s,'base64')/4,0)
  assert.equal(params,5228400)
  assert.equal(Object.keys(packed).filter(k=>k.endsWith('norm1.weight')).length,5)
  const page=require('node:fs').readFileSync(require.resolve('../demo/Fadhips.html'),'utf8')
  assert.ok(page.includes('const packed='+JSON.stringify(packed)))
  assert.ok(page.includes(require('node:fs').readFileSync(require.resolve('../web'),'utf8').trim()))
})
test('Permintaan terminal dibatasi dan tidak dikirim ke web',()=>{
  for(const q of ['jalankan ls; echo 1','jalankan cat /etc/passwd','jalankan python -c "print(1)"','jalankan faktorial 101','jalankan fibonacci -1','jalankan urutkan 1 2 && pwd','jalankan curl https://example.org']){
    const result=answer(q,[],'auto')
    assert.equal(result[1],'Terminal · tidak dijalankan',q)
    assert.equal(web.automatic(q,result),null)
  }
  for(const [q,id] of [['cek versi python','versi'],['jalankan faktorial 6','faktorial'],['jalankan python --version','versi'],['jalankan urutkan -1 5 2','urut'],['jalankan pwd','folder']]){
    const result=answer(q,[],'auto')
    assert.equal(result[2][0],id,q)
    assert.equal(web.automatic(q,result),null)
  }
  assert.equal(answer('jalankan ls',[],'raw')[1],'Transformer')
  assert.match(answer('apa itu svg',[],'auto')[0],/vektor/)
})
test('Kosakata 2.0, konteks panjang, dan percakapan lokal',()=>{
  const {encode}=require('../engine')
  const pairs=require('../model/pairs.json')
  assert.equal(pairs.length+260,8192)
  const packed=require('../model/weights.json')
  assert.equal(Buffer.byteLength(packed['position.weight'],'base64')/(4*144),4096)
  assert.equal(Buffer.byteLength(packed['token.weight'],'base64')/(4*144),8192)
  assert.ok(encode('binary search').some(i=>i>1023))
  assert.equal(encode('a '.repeat(2046)+'a').length,4093)
  assert.match(answer('a '.repeat(2047)+'a',[],'raw')[0],/4\.093/)
  const q='apa itu binary search'
  assert.match(answer(q,[],'auto')[0],/terurut/)
  assert.match(answer('contohnya',[{q}], 'auto')[0],/1, 3, 5/)
  const doc='Berdasarkan teks: '+ 'Hujan turun. '.repeat(220)+'Pemenang lomba bernama Nisa. Pertanyaan: Siapa pemenang lomba?'
  const result=answer(clean(doc),[],'auto',undefined,doc)
  assert.equal(result[0],'Pemenang lomba bernama Nisa.')
  assert.equal(web.automatic(doc,result),null)
  assert.equal(web.automatic('Ringkas teks: berita hari ini',answer('ringkas teks: berita hari ini',[],'auto')),null)
})

test('Dua topik, rujukan berurutan, perubahan topik dan batas sesi',()=>{
 const history=[]
 function ask(q){
   const result=answer(q,history,'auto')
   assert.equal(web.automatic(q,result),null,q)
   const [a,source,topic]=result
   history.unshift({q,answer:a,topic,source})
   return a
 }
 ask('beda ram dan ssd')
 assert.match(ask('yang pertama'),/RAM/)
 assert.match(ask('kalau yang kedua'),/SSD/)
 assert.match(ask('contohnya dong'),/SSD/)
 ask('apa itu binary search')
 assert.match(ask('beri contoh dong'),/1, 3, 5/)
 assert.match(ask('maksudnya apa'),/terurut/)
 ask('apa itu github')
 assert.match(ask('kasih contoh'),/Issues/)
 assert.match(answer('yang kedua',[],'auto')[0],/dua topik/)
 assert.match(answer('contohnya',[{q:'halo'},...history],'auto')[0],/topik apa/)
})
test('Hitungan bertahap memakai hasil terakhir dan berhenti bila berganti topik',()=>{
 let h=[]
 for(const [q,expected] of [['8 kali 7','56'],['lalu tambah 4','60'],['hasilnya dibagi 3','20'],['kurangi 0,5','19,5'],['kali 2','39']]){
   const [a]=answer(q,h,'auto')
   assert.equal(a,'Hasilnya '+expected+'.')
   h.unshift({q,answer:a})
 }
 assert.match(answer('bagi 0',h,'auto')[0],/nol/)
 assert.match(answer('kali 2',[{q:'halo',answer:'Halo!'},...h],'auto')[0],/awal/)
 assert.match(answer('kali 2',[],'auto')[0],/awal/)
})

test('Permintaan kode menghasilkan berkas lokal tanpa pencarian',()=>{
 const h=[]
 for(const [q,match] of [['coba buat kode html sederhana',/^<!doctype html>.*<h1>.*<\/html>$/s],['tambahkan css warna biru',/#174ea6/],['tambahin tombol',/<button.*<\/script>/s],['buatkan website dengan formulir',/<form>/],['bikin kode python sederhana',/print/],['contoh kode javascript perulangan',/console.log/],['buat kode css',/body/],['buat kode',/bahasa apa/]]){
   const result=answer(q,h,'auto')
   assert.match(result[0],match,q)
   assert.equal(web.automatic(q,result),null,q)
   h.unshift({q,answer:result[0]})
 }
 assert.doesNotMatch(answer('apa itu html',[],'auto')[0],/^<!doctype/)
 assert.match(answer('buat kode html sederhana',[],'local')[0],/<html/)
})

test('Model kode menghasilkan perulangan lintas bahasa dan menolak batas yang belum didukung',()=>{
 const history=[]
 for(const [q,re] of [['tolong bikin kode Python ganjil sampai 12',/range\(1, 12 \+ 1, 2\)/],['versi js',/let i = 1; i <= 12; i \+= 2/],['ubah jadi genap',/let i = 2; i <= 12; i \+= 2/],['sampai 20',/i <= 20/]]){
   const result=answer(clean(q),history,'auto')
   assert.match(result[0],re)
   assert.match(result[1],/^Model kode/)
   assert.equal(web.automatic(q,result),null)
   history.unshift({q,answer:result[0]})
 }
 assert.equal(answer('sampai 13',history,'code')[1],'Klarifikasi')
 assert.equal(answer('versi js',[],'auto')[1].startsWith('Model kode'),false)
 assert.equal(answer('buat html login',[],'code')[1],'Klarifikasi')
 assert.match(answer('buat html produk merah dengan tombol',[],'code')[0],/#ac2332.*Produk kami.*<button/s)
})
