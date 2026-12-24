'use strict'
// Only send the latest prompt to the fixed, local Ollama endpoint.
let busy=false
module.exports=async function medium(messages){
  if(busy)throw Object.assign(Error('Tunggu jawaban Medium sebelumnya.'),{status:429})
  busy=true
  try{
    const raw=messages.at(-1).content.trim()
    // Most Indonesian questions in the training set are lowercase.
    // Preserve literals, code, paths, identifiers and case-sensitive requests.
    const plain=/^[\p{L} ,?!]+[.]?$/u.test(raw)&&
      !/\b(?:kode|koding|skrip|program|print|cetak|tulis\w*|buat\w*|bikin\w*|terjemah\w*|salin|huruf|kapital|nama|variabel|fungsi)\b/i.test(raw)
    const prompt=plain?raw.toLowerCase():raw
    const response=await fetch('http://127.0.0.1:11434/api/generate',{
      method:'POST',redirect:'error',signal:AbortSignal.timeout(120000),
      headers:{'content-type':'application/json'},
      body:JSON.stringify({model:'fadhips-medium:3.1',prompt,truncate:false,stream:false,options:{num_ctx:8192,num_predict:80,temperature:0}})
    })
    if(response.status===400)throw Object.assign(Error('Pesan ditolak Ollama. Coba persingkat teks agar muat dalam konteks Medium.'),{status:400})
    if(!response.ok)throw Error()
    const data=await response.json()
    if(typeof data.response!=='string'||!data.response.trim())return 'Model Medium belum menghasilkan teks. Coba pertanyaan singkat atau pilih Asisten otomatis.'
    return data.response.trim()
  }catch(e){
    if(e.status===400)throw e
    throw Error('Medium tidak merespons. Pastikan Ollama aktif dan jalankan bash Mulai.sh --medium.')
  }finally{busy=false}
}
