// Jalankan dengan node training/uji_intent.cjs [lokasi id-ID.jsonl]
const {test}=require('node:test')
const assert=require('node:assert/strict')
const {answer,clean,classifyIntent}=require('../engine')
function chat(...messages){
  const history=[]
  for(const q of messages){
    const [text,source,topic]=answer(clean(q),history,'auto')
    history.unshift({q,answer:text,source,topic})
  }
  return history[0].answer
}
test('Pertanyaan kemampuan setelah perkenalan',()=>{
  for(const q of ['bisa apa saja','bisa apa aja?','Kamu bisa apa saja sih?', 'apa saja yang bisa kamu lakukan','bisa ngapain aja','apa kemampuanmu','fitur kamu apa','kamu bisa bantu apa','kamu bisa apa','help']){
    assert.match(chat('hi','kamu ini siapa',q),/Aku bisa menjelaskan 144 topik/)
  }
  assert.doesNotMatch(chat('apa itu CPU'),/144 topik/)
})
test('Maksud, konteks dan batas layanan lokal',()=>{
  assert.equal(classifyIntent('bikin aku ketawa').label,'general_joke')
  assert.match(chat('bikin aku ketawa'),/komputer/)
  assert.match(chat('bikin aku ketawa','lagi'),/matematika/)
  assert.match(chat('main tebak tebakan','sisir','lagi','jam'),/Benar/)
  assert.match(chat('berapa dua puluh lima persen dari seratus'),/= 25\./)
  assert.match(chat('tujuh kali sembilan'),/= 63\./)
  assert.match(chat('empat dibagi nol'),/tidak terdefinisi/)
  assert.match(chat('jam berapa di Bali'),/Asia\/Makassar/)
  assert.match(chat('jam berapa di London'),/Europe\/London/)
  assert.match(chat('besok hujan gak'),/BMKG/i)
  assert.match(chat('pasang alarm jam tujuh'),/Tidak ada jadwal/)
  assert.match(chat('resep nasi goreng'),/tumis/)
  assert.match(chat('aku mau nonton film','yang lain'),/Ngeri-Ngeri/)
  assert.match(chat('bagaimana cara membuat website'),/index.html/)
  assert.doesNotMatch(chat('bagaimana cara membuat robot'),/resep/)
  const list=chat('tambah roti ke daftar belanja','tambah susu ke daftar belanja','hapus roti dari daftar belanja','lihat daftar belanja')
  assert.match(list,/1\. susu/)
  assert.doesNotMatch(list,/roti/)
  assert.match(chat('lihat daftar belanja'),/kosong/)
  assert.match(chat('tambah belajar ke daftar tugas','lihat daftar belanja'),/kosong/)
})
if(process.argv[2])test('Evaluasi JS pada partisi test MASSIVE',()=>{
  const rows=require('fs').readFileSync(process.argv[2],'utf8').trim().split('\n').map(l=>JSON.parse(l))
  const held=rows.filter(r=>r.partition==='test')
  const correct=held.filter(r=>classifyIntent(r.utt).label===r.intent).length
  console.log('MASSIVE',correct,held.length)
  assert.equal(held.length,2974)
  assert.equal(correct,2501)
})

test('Sapaan mandiri dan sapaan sebelum pertanyaan',()=>{
  const {greetingBody}=require('../engine')
  for(const q of ['hallo','HALLO!!!','halo','haloo','halloooo 👋','👋🏽 Haaalloo kak!','hello','hlo','hai','hi','heyy','hallo Fadhips','halo halo','selamat pagi'])assert.match(chat(q),/^Halo!/,q)
  assert.match(chat('Assalamu’alaikum'),/^Waalaikumsalam/)
  assert.match(chat('hallo, kamu bisa apa?'),/144 topik/)
  assert.match(chat('Hai Fadhips, 7 + 8?'),/15/)
  assert.match(chat('hallo, namaku Fadhil','siapa namaku'),/Fadhil/)
  assert.match(chat('hallo, apa itu CPU?'),/prosesor/)
  for(const q of ['halogen','halloween','hitung','halusinasi','cetak halo di python'])assert.equal(greetingBody(q),null)
})
