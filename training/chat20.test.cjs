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
