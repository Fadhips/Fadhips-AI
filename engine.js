// Inferensi CPU satu token per langkah, dengan cache key/value tiap lapisan.
const packed=require('./model/weights.json'), pairs=require('./model/pairs.json'), db=require('./model/db.json');
const W={}, bytes=[[],[],[],[],...Array.from({length:256},(_,i)=>[i])], rank=new Map()
for(let [a,b] of pairs){rank.set(a*2048+b,bytes.length);bytes.push([...bytes[a],...bytes[b]])}
function encode(s){
 let ids=[]
 for(let part of s.match(/\s+|\S+/gu)||[]){
  let v=Array.from(new TextEncoder().encode(part),x=>x+4)
  while(v.length>1){
   let best=1e9
   for(let i=1;i<v.length;i++)best=Math.min(best,rank.get(v[i-1]*2048+v[i])??1e9)
   if(best===1e9)break
   let [a,b]=pairs[best-260],next=[]
   for(let i=0;i<v.length;i++)if(v[i]===a&&v[i+1]===b){next.push(best);i++}else next.push(v[i])
   v=next
  }
  ids.push(...v)
 }
 return ids
}
const vec=(n,f)=>Float32Array.from({length:n},(_,i)=>f(i)),D=144,H=36
function dense(x,k,att=false){
 let w=W[k+(att?'_weight':'.weight')],b=W[k+(att?'_bias':'.bias')]
 return vec(b.length,i=>{let v=b[i],p=i*x.length;for(let j=0;j<x.length;j++)v+=w[p+j]*x[j];return v})
}
function norm(x,k){
 let avg=x.reduce((s,a)=>s+a,0)/D,sd=Math.sqrt(x.reduce((s,a)=>s+(a-avg)**2,0)/D+1e-5)
 return vec(D,i=>(x[i]-avg)/sd*W[k+'.weight'][i]+W[k+'.bias'][i])
}
function gelu(x){
 let z=Math.abs(x)/Math.SQRT2,t=1/(1+.3275911*z)
 let erf=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-z*z)
 return .5*x*(1+Math.sign(x)*erf)
}
function generate(s,onChunk){
 const decoder=new TextDecoder()
 let partial='', emitted=0
 function flush(chunk){
  if(!onChunk)return
  partial+=decoder.decode(chunk,{stream:chunk!==undefined})
  const trimmed=partial.trim()
  if(trimmed.length>emitted){
   onChunk(trimmed.slice(emitted))
   emitted=trimmed.length
  }
 }
 let ids=encode(s)
 if(!ids.length||ids.length>60)return 'Gunakan pertanyaan pendek, maksimal 60 token.'
 if(!W['token.weight'])for(let [k,v] of Object.entries(packed))W[k]=new Float32Array(Uint8Array.from(atob(v),c=>c.charCodeAt(0)).buffer)
 let seq=[1,...ids,2],out=[],cache=[[],[],[]]
 for(let pos=0;pos<63;pos++){
  let x=vec(D,i=>W['token.weight'][D*seq[pos]+i]+W['position.weight'][D*pos+i])
  for(let l=0;l<3;l++){
   let k='blocks.'+l+'.',q=dense(norm(x,k+'norm1'),k+'self_attn.in_proj',true),bank=cache[l],z=new Float32Array(D)
   bank.push(q)
   for(let h=0;h<D;h+=H){
    let scores=bank.map(r=>{let v=0;for(let i=h;i<h+H;i++)v+=q[i]*r[D+i];return v/6})
    let max=Math.max(...scores),e=scores.map(a=>Math.exp(a-max)),sum=e.reduce((a,b)=>a+b)
    bank.forEach((r,j)=>{for(let i=h;i<h+H;i++)z[i]+=e[j]/sum*r[2*D+i]})
   }
   let att=dense(z,k+'self_attn.out_proj')
   x=x.map((v,i)=>v+att[i])
   let ff=dense(dense(norm(x,k+'norm2'),k+'linear1').map(gelu),k+'linear2')
   x=x.map((v,i)=>v+ff[i])
  }
  if(pos===seq.length-1){
   let logits=dense(norm(x,'head.0'),'head.1'),token=logits.indexOf(Math.max(...logits))
   if(token<4)break
   out.push(...bytes[token]);seq.push(token);if(onChunk)flush(Uint8Array.from(bytes[token]))
  }
 }
 flush()
 return new TextDecoder().decode(Uint8Array.from(out)).trim()||'Aku belum bisa menjawab.'
}
const [terms,...encoded]=require('./model/topik.json')
const [inputW,inputB,outputW,outputB]=encoded.map(v=>new Float32Array(Uint8Array.from(atob(v),c=>c.charCodeAt(0)).buffer))
function predictTopic(s){
 let ids=new Set()
 for(let word of s.match(/[a-z0-9]+/g)||[]){
  let w='^'+word+'$'
  for(let j=0;j<w.length-2;j++)ids.add((w.charCodeAt(j)*961+w.charCodeAt(j+1)*31+w.charCodeAt(j+2))%2048)
 }
 let h=inputB.map((v,i)=>{for(let id of ids)v+=inputW[2048*i+id];return Math.max(v,0)})
 let y=outputB.map((v,i)=>h.reduce((a,b,j)=>a+b*outputW[96*i+j],v))
 let high=Math.max(...y),t=terms[y.indexOf(high)],p=1/y.reduce((a,b)=>a+Math.exp(b-high),0)
 let words=' '+s.replace(/[^a-z0-9]+/g,' ')+' '
 return p>.65&&words.includes(' '+t+' ')?t:null
}

const clean=s=>s.toLowerCase().replace(/^[ ?!.]+|[ ?!.]+$/g,'').trim().replace(/\s+/g,' ')
const examples={
 'variabel':'umur = 20','list':'buah = ["apel", "jeruk"]','string':'nama = "Fadhil"','integer':'jumlah = 42','boolean':'aktif = True','loop':'for i in range(3):\n    print(i)','fungsi':'def tambah(a, b):\n    return a + b\n\nprint(tambah(2, 3))','python':'print("Halo, dunia!")','dictionary':'profil = {"nama": "Fadhil"}','tuple':'posisi = (3, 4)','float':'suhu = 27.5','kelas':'class Kucing:\n    def suara(self):\n        return "Meong"','modulo':'print(17 % 5)  # 2','indeks':'print(["apel", "jeruk"][0])','gpu':'Intel UHD Graphics adalah salah satu GPU terintegrasi.','cpu':'Intel Core i3-1215U adalah contoh CPU laptop.','tokenizer':'Buka rincian token di bawah jawabanku untuk melihat hasilnya.','ai':'Pengenalan bentuk di Studio media memakai jaringan saraf kecil.'}
const topics=Object.keys(db).filter(q=>q.startsWith('apa itu ')).map(q=>q.slice(8))
function answer(q,history,mode,onChunk){
 if(mode==='raw')return [generate(q,onChunk),'Transformer']

 let name=/^(?:namaku|nama saya|nama aku|panggil aku) ([a-z -]{1,40})$/
 for(let t of [q,...history.map(m=>clean(m.q))]){
  let r=t.match(name)
  if(r&&(t===q||/^(siapa namaku|siapa nama saya|siapa nama aku|ingat namaku)$/.test(q)))return ['Namamu '+r[1].replace(/\b[a-z]/g,x=>x.toUpperCase())+'.','Memori sesi']
 }
 if(/^(ulangi|ulangi jawaban tadi|jelaskan lagi)$/.test(q)&&history[0])return [history[0].answer,'Memori sesi',history[0].topic]
 let calc=q.match(/^(?:(?:berapa|hitung) )?(-?\d{1,8}(?:[.,]\d+)?)\s*(tambah|ditambah|kurang|dikurangi|kali|dikali|bagi|dibagi|modulo|[+*/x%\-])\s*(-?\d{1,8}(?:[.,]\d+)?)$/)
 if(calc){
 let a=Number(calc[1].replace(',','.')),b=Number(calc[3].replace(',','.')),op=calc[2],result
 if(['tambah','ditambah','+'].includes(op))result=a+b
 else if(['kurang','dikurangi','-'].includes(op))result=a-b
 else if(['kali','dikali','*','x'].includes(op))result=a*b
 else if(!b)return ['Pembagian dengan nol tidak terdefinisi.','Kalkulator']
 else if(['%','modulo'].includes(op))result=a-Math.floor(a/b)*b
 else result=a/b
 return ['Hasilnya '+Number(result.toPrecision(15)).toString().replace('.',',')+'.','Kalkulator']
 }
 if(/^berapa kuadrat \d{1,7}$/.test(q))return ['Hasilnya '+Number(q.split(' ')[2])**2+'.','Kalkulator']
 let key=q.replace(/^(?:apa itu|apa arti|apa yang dimaksud dengan|aku mau tahu tentang|jelaskan tentang|tolong jelaskan|jelaskan|apa pengertian|bisa jelaskan|apa maksud|bagaimana dengan|kalau|apa fungsi dari|apa sih|apa artinya|contoh kode|contoh|buatkan contoh|kasih contoh|beri contoh) /,'').replace(/ (itu apa|itu apa sih|dong|di python)$/,'')
 if(/^(contohnya|contohnya apa|kasih contoh|beri contoh|contoh dong)$/.test(q))key=history.find(m=>m.topic)?.topic
 if(q.includes('contoh')&&Object.hasOwn(examples,key))return [examples[key],'Contoh lokal',key]
 if(Object.hasOwn(db,q)){
 let s=generate(q)
 return [db[q],s===db[q]?'Transformer · sesuai acuan':'Acuan lokal',topics.includes(key)?key:null]
 }
 if(topics.includes(key))return [db['apa itu '+key],'Glosarium',key]
 if(/^(?:makasih|terima kasih|thanks)(?: banyak)?(?: ya)?(?: fadhips)?$/.test(q))return ['Sama-sama!','Sapaan']
 if(/^(?:bagaimana |gimana )?(?:apa )?kabar(?:mu| kamu)?(?: hari ini)?$/.test(q))return ['Aku siap belajar bersama kamu!','Sapaan']
 if(/^(?:halo |hai )?(?:siapa (?:kamu|namamu)|kamu (?:ini )?siapa)(?: fadhips)?$/.test(q))return ['Aku Fadhips, chatbot kecil untuk belajar AI.','Profil lokal']
 if(/^(?:(?:buatkan|beri|kasih|tulis) )?(?:contoh )?(?:kode |program )?(?:cetak|print|tampilkan) (?:halo|hello world)(?: di python)?$/.test(q))return [q.includes('hello')?'print("Hello world")':'print("Halo")','Contoh Python']
 if(/^(?:buatkan |contoh |kode |program |python |cara )/.test(q)){
 const snippets={'faktorial':'import math\nprint(math.factorial(5))','ganjil':'for n in range(1, 11, 2):\n    print(n)','genap':'for n in range(2, 11, 2):\n    print(n)','luas persegi':'sisi = 5\nprint(sisi ** 2)','rata-rata':'nilai = [75, 80, 90]\nprint(sum(nilai) / len(nilai))','input':'nama = input("Nama kamu? ")\nprint("Halo", nama)','penjumlahan':'a, b = 3, 5\nprint(a + b)','perulangan':examples.loop}
 for(let [k,v] of Object.entries(snippets))if(q.includes(k))return [v,'Contoh Python']
 }
 if(/^(halo|hai|hei|pagi|malam|siang|sore)( fadhips)?$/.test(q))return ['Halo! Mau mencoba Python atau Studio media?','Sapaan']
 if(/^(bantuan|kamu bisa apa|apa yang bisa kamu lakukan)$/.test(q))return ['Aku bisa menjelaskan dasar AI dan Python, menghitung dua angka, dan memberi contoh kode. Coba “apa itu loop?” lalu “contohnya?”.','Panduan']
 let predicted=predictTopic(q)
 if(predicted)return [db['apa itu '+predicted],'Prediksi topik · glosarium',predicted]
 return ['Aku belum mengenali pertanyaan itu. Coba istilah di Panduan belajar atau tambahkan jawaban di Catatan pribadi.','Bantuan']
}

module.exports = {clean, answer, topics, encode}
