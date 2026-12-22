const {answer,clean}=require('../engine')
const {sets}=require('./hasil20.json')
let mismatch=0
for(const [name,rows] of Object.entries(sets)){
 let hits=0
 for(const {q,expected,output} of rows){
   const text=answer(clean(q),[],'raw')[0]
   if(text!==output){mismatch++;console.log('Berbeda',q,text)}
   if(text===expected)hits++
 }
 console.log(name,hits,rows.length)
}
console.log('Perbedaan JS dan Python',mismatch)
if(mismatch)process.exitCode=1
