// Slow integration test for the actual CPU forward pass up to the context limit.
const assert=require('node:assert/strict')
const {encode,answer}=require('../engine')
const q='a '.repeat(2046)+'a'
assert.equal(encode(q).length,4093)
console.time('Prefill 4093')
const result=answer(q,[],'raw')
console.timeEnd('Prefill 4093')
assert.equal(result[1],'Transformer')
assert.doesNotMatch(result[0],/Batas masukan/)
console.log(JSON.stringify(result))
