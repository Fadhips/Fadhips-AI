// Evaluate raw generation separately from validated assistant templates.
const fs=require('node:fs')
const file=require.resolve('../model/weights.json')
require(file)
require.cache[file].exports=JSON.parse(fs.readFileSync(process.argv[2]+'/weights.json','utf8'))
const {answer}=require('../engine')
const prompts=['coba buat kode html sederhana','bikinin html simpel','contoh halaman html untuk belajar','tulis website sederhana dong','tolong buat kode html dasar']
const ref='<!doctype html>\n<html lang="id">\n<title>Halo</title>\n<h1>Halo, dunia!</h1>\n</html>'
for(const q of prompts){
 const [s]=answer(q,[],'raw')
 console.log(JSON.stringify({q,match:s===ref,output:s}))
}
