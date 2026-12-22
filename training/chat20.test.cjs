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
test('Arsitektur 1.11 dan kesamaan bobot demo mandiri',()=>{
  const packed=require('../model/weights.json')
  const params=Object.values(packed).reduce((n,s)=>n+Buffer.byteLength(s,'base64')/4,0)
  assert.equal(params,1558960)
  assert.equal(Object.keys(packed).filter(k=>k.endsWith('norm1.weight')).length,5)
  const page=require('node:fs').readFileSync(require.resolve('../demo/Fadhips.html'),'utf8')
  assert.ok(page.includes('const packed='+JSON.stringify(packed)))
  assert.ok(page.includes(require('node:fs').readFileSync(require.resolve('../web'),'utf8').trim()))
})
