const test=require('node:test')
const assert=require('node:assert/strict')
const {answer,clean}=require('../engine')
const {automatic}=require('../web')
function chat(){
 const history=[]
 return original=>{
   const q=clean(original)
   const r=answer(q,history,'auto',undefined,original)
   assert.equal(automatic(original,r),null,original)
   history.unshift({original,q,answer:r[0],topic:r[2],source:r[1]})
   return r[0]
 }
}
test('Rujukan lokal mempertahankan ejaan dan berhenti saat topik berganti',()=>{
 const ask=chat()
 ask('Tolong rangkum ini: Aditya memenangkan lomba. Acara berlangsung di Garut. Peserta pulang sore hari. Panitia membawa hadiah.')
 assert.match(ask('Siapa pemenangnya?'),/Aditya/)
 assert.match(ask('Di mana acaranya?'),/Garut/)
 assert.match(ask('Apa itu CPU?'),/CPU/)
})
test('Singkatan, batas permintaan kode dan soal ambigu',()=>{
 const ask=chat()
 assert.match(ask('Ubah jadi formal: gw blm pgn pulang.'),/Saya belum ingin pulang/)
 assert.doesNotMatch(ask('jangan buat kode html'),/<!doctype/i)
 assert.match(ask('aku punya 10 jeruk, beli 4 dan kasih 2, berapa sisanya?'),/belum yakin/)
 assert.match(ask('aku punya 72 jeruk lalu hilang 9, berapa sisanya?'),/\b63\b/)
})
