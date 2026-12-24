// Inferensi CPU satu token per langkah, dengan cache key/value tiap lapisan.
const fadWeb=require('./web')
const packed=require('./model/weights.json'), pairs=require('./model/pairs.json'), db=require('./model/db.json');
const W={}, bytes=[[],[],[],[],...Array.from({length:256},(_,i)=>[i])], rank=new Map()
for(let [a,b] of pairs){rank.set(a*8192+b,bytes.length);bytes.push([...bytes[a],...bytes[b]])}
const contextLimit=4096, maxPrompt=contextLimit-3
function encode(s){
 let ids=[]
 for(let part of s.match(/\s+|\S+/gu)||[]){
  let v=Array.from(new TextEncoder().encode(part),x=>x+4)
  while(v.length>1){
   let best=1e9
   for(let i=1;i<v.length;i++)best=Math.min(best,rank.get(v[i-1]*8192+v[i])??1e9)
   if(best===1e9)break
   let [a,b]=pairs[best-260],next=[]
   for(let i=0;i<v.length;i++)if(v[i]===a&&v[i+1]===b){next.push(best);i++}else next.push(v[i])
   v=next
  }
  for(const token of v)ids.push(token)
 }
 return ids
}
const vec=(n,f)=>{const a=new Float32Array(n);for(let i=0;i<n;i++)a[i]=f(i);return a},D=144,H=36
function dense(x,k,att=false){
 let w=W[k+(att?'_weight':'.weight')],b=W[k+(att?'_bias':'.bias')]
 const y=new Float32Array(b.length)
 for(let i=0,p=0;i<b.length;i++){
  let v=b[i]
  // Model widths 144 and 1280 are divisible by four.
  for(let j=0;j<x.length;j+=4){
   v+=w[p++]*x[j]
   v+=w[p++]*x[j+1]
   v+=w[p++]*x[j+2]
   v+=w[p++]*x[j+3]
  }
  y[i]=v
 }
 return y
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
 if(!ids.length||ids.length>maxPrompt)return 'Batas masukan Transformer adalah 4.093 token. Sisakan ruang untuk jawaban.'
 if(!W['token.weight'])for(const [k,v] of Object.entries(packed)){
   const raw=atob(v),bytes=new Uint8Array(raw.length)
   for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i)
   W[k]=new Float32Array(bytes.buffer)
 }
 const scores=new Float64Array(contextLimit)
 let seq=[1,...ids,2],out=[],cache=Object.keys(packed).filter(k=>k.endsWith('norm1.weight')).map(()=>[])
 for(let pos=0;pos<Math.min(contextLimit-1,ids.length+2+192);pos++){
  let x=vec(D,i=>W['token.weight'][D*seq[pos]+i]+W['position.weight'][D*pos+i])
  for(let l=0;l<cache.length;l++){
   let k='blocks.'+l+'.',q=dense(norm(x,k+'norm1'),k+'self_attn.in_proj',true),bank=cache[l],z=new Float32Array(D)
   bank.push(q)
   for(let h=0;h<D;h+=H){
    let max=-Infinity,sum=0
    for(let j=0;j<bank.length;j++){
     const r=bank[j]
     let v=0
     for(let i=h;i<h+H;i++)v+=q[i]*r[D+i]
     scores[j]=v/6
     if(scores[j]>max)max=scores[j]
    }
    for(let j=0;j<bank.length;j++)sum+=(scores[j]=Math.exp(scores[j]-max))
    for(let j=0;j<bank.length;j++){
     const r=bank[j],weight=scores[j]/sum
     for(let i=h;i<h+H;i++)z[i]+=weight*r[2*D+i]
    }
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
// MASSIVE 1.1 id-ID, FitzGerald et al., CC BY 4.0. See training/MASSIVE.md.
function intentClassifier(intentModel){
const intentIDF=new Float32Array(Uint8Array.from(atob(intentModel.idf),c=>c.charCodeAt(0)).buffer)
const intentWeights=Int8Array.from(atob(intentModel.weights),c=>c.charCodeAt(0))
return function classify(text){
 const tokens=text.toLowerCase().match(/[a-z0-9]+/g)||[]
 const ids=new Set()
 function add(term){
   let h=0
   for(const c of term)h=(h*31+c.charCodeAt(0))%intentIDF.length
   ids.add(h)
 }
 tokens.forEach((word,i)=>{
   add('w'+word)
   if(i)add(tokens[i-1]+' '+word)
   const padded='^'+word+'$'
   for(const n of [3,4])for(let j=0;j+n<=padded.length;j++)add(padded.slice(j,j+n))
 })
 const {labels,scale,bias}=intentModel
 const scores=new Float64Array(labels.length)
 let length=0
 for(const id of ids){
   const v=intentIDF[id]
   length+=v*v
   for(let k=0;k<scores.length;k++)scores[k]+=v*intentWeights[id*scores.length+k]
 }
 for(let i=0;i<scores.length;i++)scores[i]=bias[i]+scores[i]*scale[i]/(Math.sqrt(length)||1)
 const best=Math.max(...scores),index=scores.indexOf(best)
 scores[index]=-Infinity
 return {label:labels[index],score:best,margin:best-Math.max(...scores)}
}
}
const classifyIntent=intentClassifier(require('./model/intent.json'))
const classifyParaphrase=intentClassifier(require('./model/parafrasa.json'))
const materi=require('./model/materi.json')
for(const [key,[desc,sample]] of Object.entries(materi)){
 db['apa itu '+key]=desc
 examples[key]=sample
}
Object.assign(examples,{
 ram:'Saat kamu membuka browser, tab aktif memakai RAM. Menutup tab bisa membebaskan sebagian memori.',
 ssd:'Berkas yang kamu simpan di SSD tetap ada setelah laptop dimatikan.',
 api:'Aplikasi cuaca meminta prakiraan dari server melalui API lalu menampilkannya di layar.',
 git:'git status',linux:'pwd menampilkan folder kerja di terminal Linux.',terminal:'ls -lah',
 model:'Fadhips Chat memprediksi token berikutnya dari teks masukan.',
 parameter:'Bobot yang menghubungkan dua neuron merupakan satu parameter.',
 dataset:'Daftar 100 foto berlabel kucing dan anjing bisa menjadi dataset klasifikasi.',
 prompt:'“Jelaskan gravitasi untuk anak SD dalam dua kalimat” adalah contoh prompt.',
 token:'Kata panjang bisa dipecah menjadi beberapa token. Buka rincian token di demo.',
 transformer:'Saat membaca “Budi memegang buku lalu membacanya”, attention dapat membantu mengaitkan “nya” dengan buku.',
 llm:'Model keluarga Llama adalah contoh LLM.',chatbot:'Fadhips menjawab pertanyaan di aplikasi chat.',
 html:'<h1>Halo dunia</h1>',css:'h1 { color: blue }',javascript:'console.log("Halo dunia")',
 sql:'SELECT nama FROM siswa WHERE nilai >= 75;',database:'Perpustakaan menyimpan judul buku dan data peminjaman dalam database.',
 json:'{"nama":"Ayu","kelas":8}',rekursi:'def faktorial(n):\n    return 1 if n <= 1 else n * faktorial(n-1)',
 'machine learning':'Penyaring spam belajar dari email yang sudah ditandai spam atau aman.',
 'deep learning':'Jaringan berlapis dapat belajar mengenali tepi, bentuk lalu objek dalam foto.',
 algoritma:'Untuk mencari angka terbesar, simpan angka pertama lalu ganti setiap kali menemukan angka yang lebih besar.',
 bug:'Mengakses buah[3] pada list berisi tiga elemen menyebabkan IndexError.',
 epoch:'Jika ada 100 sampel dan tiap batch berisi 10 sampel, satu epoch berisi 10 batch.',
 batch:'Pada batch size 8, model memproses delapan sampel sekaligus.',
 overfitting:'Model menjawab soal latihan dengan benar tetapi gagal saat susunan katanya diganti.',
 loss:'Jika targetnya 5 dan prediksinya 3, galat kuadratnya (5 − 3)² = 4.',
 akurasi:'Jika 8 dari 10 prediksi benar, akurasinya 80%.'
})
const topics=Object.keys(db).filter(q=>q.startsWith('apa itu ')).map(q=>q.slice(8))
const aliases={'kecerdasan buatan':'ai','artificial intelligence':'ai','pembelajaran mesin':'machine learning',
 'memori sementara':'ram','prosesor':'cpu','kartu grafis':'gpu','basis data':'database','perulangan':'loop',
 'bilangan bulat':'integer','sistem operasi linux':'linux','repo':'repositori','git hub':'github',
 'gguf':'gguf','node js':'node.js','nodejs':'node.js','js':'javascript','alamat ip':'ip address',
 'wi fi':'wifi','kunci api':'api key','pemrograman python':'python','phython':'python','pyhton':'python',
 'jaringan syaraf':'jaringan saraf','prompting':'prompt','penguapan':'evaporasi','pengembunan':'kondensasi','persen':'persentase','padanan kata':'sinonim','lawan kata':'antonim'}
const termsByLength=[...new Set([...topics,...Object.keys(aliases)])].sort((a,b)=>b.length-a.length)
function words(s){return clean(s).replace(/[^a-z0-9]+/g,' ').trim()}
function subjects(s){
 let line=' '+words(s)+' ', found=[]
 for(const term of termsByLength){
   const part=' '+words(term)+' ', pos=line.indexOf(part)
   if(pos<0)continue
   found.push([pos,aliases[term]||term])
   line=line.split(part).join(' '.repeat(part.length))
 }
 const result=[...new Set(found.sort((a,b)=>a[0]-b[0]).map(x=>x[1]))]
 if(result.length>1&&result[0]==='fungsi'&&/^((apa|sih|kegunaan|jelaskan|itu|tolong) )*fungsi (dari )?/.test(words(s))&&result[1]!=='python')result.shift()
 return result
}
function conversation(q,history){
 const s=words(q),say=(text,label='Percakapan')=>[text,label]
 // Read only user turns supplied in this conversation.
 for(const [pattern,ask,label] of [
   [/^(?:hobiku|hobi saya|hobi aku|aku hobi) (.{1,48})$/, /^(?:apa hobiku|hobiku apa|apa hobi saya|masih ingat hobiku)$/, 'Hobimu'],
   [/^(?:aku|saya) tinggal di ([a-z ]{2,48})$/, /^(?:aku tinggal di mana|saya tinggal di mana|di mana aku tinggal|aku tinggal dimana|di mana saya tinggal)$/, 'Kamu tinggal di'],
   [/^(?:warna favoritku|warna favorit saya) ([a-z ]{2,30})$/, /^(?:apa warna favoritku|warna favoritku apa|apa warna favorit saya)$/, 'Warna favoritmu']
 ]){
   if(ask.test(s)){
     const saved=history.map(h=>clean(h.q).match(pattern)).find(Boolean)
     return say(saved?label+' '+saved[1]+'.':'Aku belum menemukan informasi itu di percakapan terbaru.','Memori sesi')
   }
   const saved=q.match(pattern)
   if(saved && !/^(?:apa|di mana|mana|dimana)$/.test(saved[1]))return say(label+' '+saved[1]+'. Aku bisa mengingatnya selama pesan ini masih ada dalam konteks chat.','Memori sesi')
 }
 if(/^(?:tolong )?(?:hitung |berapa )?(?:rata rata|rata-rata|median|jumlah)(?: dari)? /.test(q)){
   const list=q.replace(/^(?:tolong )?(?:hitung |berapa )?(?:rata rata|rata-rata|median|jumlah)(?: dari)? /,'').split(/(?:,\s*|\s+dan\s+|\s+)/).filter(Boolean)
   if(list.length>=2&&list.every(x=>/^-?\d{1,9}$/.test(x))){
     const values=list.map(Number).sort((a,b)=>a-b), n=values.length, total=values.reduce((a,b)=>a+b,0)
     const value=q.includes('median')?(values[Math.floor((n-1)/2)]+values[Math.floor(n/2)])/2:q.includes('jumlah')?total:total/n
     return say('Hasilnya '+Number(value.toPrecision(12)).toString().replace('.',',')+'.','Kalkulator')
   }
 }
 if(/^(?:halo |hai )?(?:pagi|siang|sore|malam|selamat (?:pagi|siang|sore|malam)|hai|halo|hi|hello|hei|p|assalamualaikum|permisi)(?: kak| bro| fadhips| semua)?$/.test(s))
   return say((s.includes('assalam')?'Waalaikumsalam!':'Halo!')+' Mau ngobrol atau ada yang ingin kamu pelajari?')
 if(/^(?:makasih|terima kasih|thanks)(?: banyak)?(?: ya)?(?: fadhips)?$/.test(q))return null
 if(/^(?:bagaimana |gimana )?(?:apa )?kabar(?:mu| kamu)?(?: hari ini)?$/.test(q))return null
 if(/^(?:halo|hai|hei) (?:lagi|kembali)$/.test(s))return say(db.halo)
 if(/^(?:oke |ok |wah )?(makasih|terima kasih|thanks|thx|tengkyu|mksh|makasi)(?: banyak| ya| bro| kak| banget| fadhips)*$/.test(s))return say('Sama-sama! Senang bisa membantu.')
 if(/^(?:dadah|bye|sampai jumpa|selamat tinggal|aku pergi dulu)/.test(s))return say('Sampai jumpa! Semoga harimu menyenangkan.')
 if(/^(?:apa|gimana|bagaimana) kabar|^lagi (?:ngapain|apa)|^kamu lagi apa/.test(s))return say('Aku siap menemani kamu. Kamu sendiri bagaimana hari ini?')
 if(/^(?:aku|saya|gue) (?:lagi |merasa |sangat )?(?:sedih|capek|lelah|kesepian|kecewa|cemas|takut)\b/.test(s))return say('Kedengarannya hari ini berat. Kalau kamu nyaman bercerita, apa yang paling mengganggu pikiranmu?')
 if(/^(?:aku|saya|gue) (?:lagi )?(?:bosan|gabut|bosen)\b/.test(s))return say('Mau main tebak-tebakan? Aku punya banyak tombol dan tombol spasi, tetapi tidak punya pintu. Benda apakah aku?')
 if(history[0]?.answer?.includes('tombol spasi')&&/^(?:keyboard|papan ketik|menyerah|nyerah|apa|gak tau|jawabannya apa)$/.test(s))return say((/keyboard|ketik/.test(s)?'Benar! ':'')+'Jawabannya keyboard, atau papan ketik.')
 if(/^(?:aku|saya) (?:lagi )?(?:senang|bahagia|gembira)\b/.test(s))return say('Ikut senang mendengarnya! Apa yang membuat harimu menyenangkan?')
 if(/^(?:tolong |kasih |beri |minta )?(?:aku |saya )?(?:motivasi|semangat)\b/.test(s))return say('Pilih satu tugas kecil yang bisa selesai dalam 10 menit. Setelah itu, tulis satu hal yang sudah kamu pahami. Mau mulai dari tugas apa?')
 if(/^(siapa (?:yang )?(?:membuat|bikin|menciptakan) (?:kamu|fadhips)|siapa (?:pembuat|pencipta)mu)$/.test(s))return say('Fadhips AI dikembangkan oleh Fadhips sebagai proyek belajar AI lokal.')
 if(/(?:cara |gimana |bagaimana |mau |ingin |pengen |mulai |tips |bantu |ajari |ajarin ).*belajar (?:bahasa )?(?:python|coding|pemrograman)|^belajar python/.test(s))
   return ['Mulai dari variabel, kondisi lalu perulangan. Coba program ini di Python.\n\nnama = input("Nama: ")\nprint("Halo", nama)\n\nLatihan berikutnya, ubah sapaan sesuai nama yang diketik.','Panduan belajar','python']
 if(/belajar (ai|kecerdasan buatan|machine learning)/.test(s))return ['Mulai dari dasar Python dan rata-rata. Lalu kumpulkan contoh berlabel, pisahkan data uji dan latih model kecil. Di Fadhips kamu bisa membandingkan Asisten lokal dengan Transformer murni.','Panduan belajar','ai']
 let m=q.match(/^(?:(?:berapa|hitung|tolong hitung) )?(\d{1,9}(?:[.,]\d+)?)\s*(?:%|persen)\s+dari\s+(\d{1,12}(?:[.,]\d+)?)$/)
 if(m){
  const [a,b]=m.slice(1).map(x=>Number(x.replace(',','.')))
  return say(a+'% × '+b+' = '+Number((a*b/100).toPrecision(15)).toString().replace('.',',')+'.','Kalkulator')
 }
 m=q.match(/^(?:(?:berapa|ubah|konversi) )?(\d{1,10}(?:[.,]\d+)?)\s*(km|m|cm|mm|kg|g|mg|jam|menit|detik|liter|ml)\s*(?:ke|jadi|berapa|=)\s*([a-z]+)$/)
 if(m){
  const group=[{km:1000,m:1,cm:.01,mm:.001},{kg:1000,g:1,mg:.001},{jam:3600,menit:60,detik:1},{liter:1000,ml:1}].find(g=>Object.hasOwn(g,m[2])&&Object.hasOwn(g,m[3]))
  if(!group)return say('Gunakan satuan sejenis, misalnya km ke m atau jam ke menit.','Konversi')
  return say(m[1]+' '+m[2]+' = '+Number((Number(m[1].replace(',','.'))*group[m[2]]/group[m[3]]).toPrecision(14)).toString().replace('.',',')+' '+m[3]+'.','Konversi')
 }
 const found=subjects(q)
 if(found.length===2 && found.includes('python') && !/beda|banding|vs/.test(s))
   found.splice(found.indexOf('python'),1)
 if(/faktorial|ganjil|genap|luas persegi|rata-rata|penjumlahan|input/.test(q)&&/kode|program|python/.test(q))return null
 const previous=()=>history.map(h=>h.topic||subjects(h.q).at(-1)).find(t=>topics.includes(t))
 if(/\b(beda|bedanya|perbedaan|bandingkan|vs|dibanding|dibandingkan)\b/.test(s)){
   if(found.length===1&&/dengan|sama|dibanding/.test(s)){
     const other=previous()
     if(other&&!found.includes(other))found.unshift(other)
   }
   if(found.length!==2)return say('Sebutkan dua topik untuk dibandingkan, misalnya “CPU vs GPU”.')
   return [found.map(k=>db['apa itu '+k]).join('\n\n'),'Perbandingan lokal',found[1]]
 }
 const follow=/^(?:(?:terus|lalu|nah|tolong|kasih|beri|boleh|coba|minta|bisa|ada|jadi) )*(?:contoh(?:nya)?|misalnya|jelasin lagi|jelaskan lagi|apa maksudnya|maksudnya|itu apa|lebih sederhana|aku belum paham|aku masih bingung|untuk apa|fungsinya)(?: apa| dong| ya| sih| gimana| sederhana| kode| lain| lagi| itu| nya| aja)*$/.test(s)
 const key=found[0]||(follow&&previous())
 if(!key)return follow?say('Topik apa yang ingin kamu bahas? Misalnya “contoh fungsi Python”.'):null
 if(/\b(contoh|contohnya|misalnya)\b/.test(s)&&Object.hasOwn(examples,key))return [examples[key],'Contoh lokal',key]
 if(follow)return [db['apa itu '+key]+(Object.hasOwn(examples,key)?'\n\nContoh praktis\n'+examples[key]:''),'Konteks percakapan',key]
 if(found.length===1 && (!topics.includes(s)||s===key) && !Object.hasOwn(db,q) &&
    (s===words(key)||Object.hasOwn(aliases,s)||/\b(apa|apaan|apakah|terangkan|arti|jelasin|jelaskan|maksud|artinya|pengertian|definisi|gimana|kalau|kalo|ngerti|paham|tentang|bahas)\b/.test(s))){
   const match=predictTopic(q)
   return [db['apa itu '+key],match===key?'Prediksi topik · glosarium':'Glosarium',key]
 }
 return null
}
const cityZones={
 'Asia/Jakarta':['wib','jakarta','bandung','medan','malang','surabaya','yogyakarta','jogja','semarang','palembang','pontianak','aceh'],
 'Asia/Makassar':['wita','bali','makassar','denpasar','mataram','manado','balikpapan','samarinda'],
 'Asia/Jayapura':['wit','papua','jayapura','ambon'],
 'Asia/Tokyo':['tokyo','jepang'],'Asia/Singapore':['singapura','singapore'],
 'Europe/London':['london'],'America/New_York':['new york'],'UTC':['utc','gmt']
}
const dayOffsets={'kemarin':-1,'hari ini':0,'sekarang':0,'besok':1,'esok':1,'besok lusa':2,'lusa':2}
function calendarRequest(text,now=new Date(),defaultZone=Intl.DateTimeFormat().resolvedOptions().timeZone){
 let s=words(text).replace(/^(?:(?:kak|tolong|coba|cek|kalau|kalo|terus|dan|lalu|jadi|apakah) )+/,'').replace(/(?: dong| ya| sih| nih| kak)+$/,'')
 let zone=defaultZone
 for(const [id,names] of Object.entries(cityZones)){
   const match=names.find(name=>s.endsWith(' di '+name)||s.endsWith(' '+name))
   if(match){zone=id;s=s.slice(0,-match.length).trim().replace(/ di$/,'');break}
 }
 const rel=s.match(/\b(besok lusa|hari ini|kemarin|besok|esok|lusa|sekarang)\b/)?.[0]
 const ask=s.replace(rel||'','').trim().replace(/\s+/g,' ')
 if(!/^(?:(?:itu |jatuh pada )?hari apa|tanggal (?:berapa|brp)|hari dan tanggal berapa|hari apa dan tanggal berapa)$/.test(ask)&&!(rel&&rel!=='sekarang'&&!ask))return null
 const date=new Intl.DateTimeFormat('en-US',{timeZone:zone,year:'numeric',month:'numeric',day:'numeric'}).formatToParts(now)
 const parts=Object.fromEntries(date.map(x=>[x.type,x.value]))
 const when=rel||'hari ini'
 const then=new Date(Date.UTC(+parts.year,parts.month-1,+parts.day+dayOffsets[when]))
 const label=when==='sekarang'?'Hari ini':when[0].toUpperCase()+when.slice(1)
 const day=then.toLocaleDateString('id-ID',{weekday:'long',timeZone:'UTC'})
 const stamp=then.toLocaleDateString('id-ID',{day:'numeric',month:'long',year:'numeric',timeZone:'UTC'})
 return {text:label+' hari '+day+', '+stamp+' ('+zone+').',query:'kalender '+stamp+' hari apa',zone}
}

function followKind(text){
 const q=words(text).replace(/^(?:(?:tolong|coba|bisa|bantu|kamu|terus|lalu|kalau|kalo|dan|sekarang) )+/,'').replace(/(?: ya| dong| sih| nih| kak)+$/,'')
 if(/^(?:cari(?:kan|in)?|cek|telusuri|search|periksa|lihat|verifikasi)(?: lagi| ulang| yang tadi| itu| jawabannya| sumbernya)?(?: di| lewat| melalui| pakai)? (?:internet|web|google|duckduckgo)(?: lagi| yang tadi| itu)?$|^(?:cari lagi|cek lagi|cari yang tadi|sumbernya|apa sumbernya|ada sumbernya|sumbernya apa|mana sumbernya|kasih sumbernya|cari sumbernya)$/.test(q))return 'ulang'
 if(/^(?:di mana|dimana|letaknya di mana|lokasinya|lokasinya di mana|lokasinya dimana|di mana lokasinya|dimana lokasinya|alamatnya|alamatnya di mana)$/.test(q))return 'lokasi'
 if(/^(?:kapan (?:didirikan|berdiri|dibangun)|berdiri (?:sejak )?kapan|tahun berapa berdiri)$/.test(q))return 'tahun berdiri'
 if(/^(?:siapa pendirinya|pendirinya siapa|siapa yang mendirikan)$/.test(q))return 'pendiri'
 if(/^(?:berapa biayanya|biayanya berapa|berapa biaya kuliahnya|biaya kuliahnya berapa)$/.test(q))return 'biaya'
 if(/^(?:sejarahnya|bagaimana sejarahnya|gimana sejarahnya)$/.test(q))return 'sejarah'
 if(/^(?:apa saja jurusannya|jurusannya apa saja|jurusannya apa aja|jurusannya|ada jurusan apa saja)$/.test(q))return 'jurusan'
 return null
}
function contextTurn(text,history,now=new Date(),zone){
 const s=words(text)
 if(/^(?:apa (?:pertanyaan|pertanyaanku|yang aku tanyakan) (?:tadi|sebelumnya)|(?:tadi )?(?:aku|saya) (?:tadi )?(?:tanya|nanya|bertanya) apa(?: tadi)?|pertanyaanku tadi apa)$/.test(s))
   return [history[0]?'Pertanyaanmu sebelumnya “'+history[0].q+'”.':'Belum ada pertanyaan sebelumnya di chat ini.','Memori sesi']
 const kind=followKind(text)
 const direct=calendarRequest(text,now,zone)
 const brief=/^(?:(?:kalau|kalo|terus|lalu|dan) )?(?:besok|lusa|kemarin|hari ini)(?: dong| ya)?$/.test(words(text))
 if(!kind&&direct&&!brief)return [direct.text,'Kalender lokal']
 if(!kind&&!brief)return null
 const clarify=['Topik mana yang ingin kamu cari? Sebutkan nama atau kata kuncinya.','Klarifikasi']
 let previous,detail=kind
 for(const item of history.slice(0,50)){
   if(item.image||item.mode==='raw'||(item.mode==='local'&&kind)||/Catatan pribadi|Memori sesi|Daftar sesi|Terminal|Bacaan lokal/.test(item.source||''))break
   const prev=followKind(item.q)
   if(prev){if(detail==='ulang')detail=prev;continue}
   if(/^(?:oke|ok|makasih|terima kasih|sip|baik|iya|ulangi jawaban tadi|tadi aku tanya apa)$/.test(words(item.q)))continue
   previous=item
   break
 }
 if(previous){
   const old=clean(previous.q)
   const cal=calendarRequest(old,now,zone)
   if(brief&&/^cuaca [a-z ]+$/i.test(old)){
     const city=old.replace(/^cuaca /,'').replace(/ (?:hari ini|besok|lusa|kemarin)$/,'')
     if(/^[a-z]{3,}(?: [a-z]{3,}){0,2}$/.test(city)&&fadWeb.automatic(old,['','Bantuan']))
       return ['Prakiraan cuaca perlu akses internet.','Konteks web',null,'cuaca '+city+' '+words(text).match(/besok|lusa|kemarin|hari ini/)[0]]
   }
   if(brief&&cal)return [calendarRequest(text,now,cal.zone).text,'Kalender lokal']
   if(kind&&cal&&detail==='ulang')return [cal.text,'Konteks web',null,cal.query]
   if(kind&&cal)return clarify
   if(kind){
     const raw=previous.original||previous.q
     if(raw.length>140||/[\r\n@{}<>:=/]/.test(raw)||/\b(?:nama|tinggal|alamat|sakit|aku|saya|gue|gw|kamu|kode|daftar|ringkas|berdasarkan|chat|ingat|simpan|jalankan|terminal|email|akun|hidupku|pribadi)\b/i.test(raw))return clarify
     const safe=fadWeb.automatic(raw,['','Bantuan'])
     if(!safe)return clarify
     const candidate=safe.replace(/^(?:apa itu|apa arti|siapa itu|siapakah|siapa|jelaskan(?: tentang)?|jelasin(?: tentang)?|tentang|profil|informasi tentang|lokasi|di mana|dimana) /i,'').replace(/ itu apa$/i,'')
     if(!/^[\p{L}\d][\p{L}\d .-]{1,90}$/u.test(candidate))return clarify
     const publicTopic=previous.web?.sources?.length||previous.topic||/^[A-Z]{2,10}$/.test(raw)||/^(?:apa itu|siapa itu|siapakah|siapa|jelaskan|jelasin|profil|cari|kapan|bagaimana|kenapa|mengapa|cuaca|harga|berita|di mana|dimana|universitas|gunung|danau|kota|provinsi|sejarah|galaksi|apa arti|berapa) /i.test(old)||/ itu apa$/.test(old)
     if(!publicTopic)return clarify
     const target=detail==='ulang'?safe:detail+' '+candidate
     return ['Untuk mencari “'+target+'”, aktifkan Asisten otomatis.','Konteks web',null,target]
   }
 }
 if(brief)return [direct.text,'Kalender lokal']
 return clarify
}
function tellTime(s,now){
 const zones=Object.entries(cityZones).filter(([,names])=>names.some(n=>(' '+s+' ').includes(' '+n+' ')))
 if(zones.length>1||/\b(kemarin|besok|lusa|lalu|depan|sampai|selisih|berapa hari|ulang tahun|libur|plus|minus)\b|\d/.test(s))
   return 'Aku bisa memeriksa waktu saat ini untuk satu zona. Coba “jam berapa di Bali sekarang?”.'
 if(!zones.length&&/\b(di|untuk|zona|waktu di|waktu bagian)\b/.test(s))return 'Sebutkan zona yang didukung, misalnya WIB, WITA, WIT, UTC, Tokyo, London atau New York.'
 const zone=zones[0]?.[0]||Intl.DateTimeFormat().resolvedOptions().timeZone
 const value=new Intl.DateTimeFormat('id-ID',{timeZone:zone,weekday:'long',day:'numeric',month:'long',year:'numeric',hour:'2-digit',minute:'2-digit',hourCycle:'h23'}).format(now)
 return value+' ('+zone+'). Berdasarkan jam perangkat yang menjalankan Fadhips.'
}
function taskCommand(s){
 const match=s.match(/^(?:tolong )?(?:buat(?:kan)?|bikin|tambah(?:kan)?|masukkan|catat|hapus|coret|lihat|tampilkan|cek|apa isi|apa saja isi) (.*)$/)
 if(!match||!/(?:^| )daftar (?:belanja|tugas)\b/.test(match[1]))return null
 const kind=s.includes('daftar tugas')?'tugas':'belanja'
 const item=match[1].replace(new RegExp('(?:ke |dari |di )?daftar '+kind+'\\b'),'').trim()
 const verb=s.replace(/^tolong /,'').split(' ')[0]
 const op=['hapus','coret'].includes(verb)?'remove':['lihat','tampilkan','cek','apa'].includes(verb)?'read':'add'
 return {kind,item,op}
}
function tasks(s,history){
 const cmd=taskCommand(s)
 if(!cmd)return null
 const items=new Set()
 for(const turn of [...history].reverse().map(h=>words(h.q)).concat(s)){
   const c=taskCommand(turn)
   if(!c||c.kind!==cmd.kind||!c.item)continue
   if(c.op==='add')items.add(c.item)
   if(c.op==='remove')items.delete(c.item)
 }
 const title='Daftar '+cmd.kind+' dari percakapan terbaru'
 return title+(items.size?'\n'+[...items].map((v,i)=>(i+1)+'. '+v).join('\n'):' masih kosong.')+
   '\nCoba “tambah '+(cmd.kind==='belanja'?'telur':'belajar')+' ke daftar '+cmd.kind+'”. Daftar hanya mengikuti 50 pesan pengguna terakhir.'
}
function writtenMath(s){
 const numbers='nol satu dua tiga empat lima enam tujuh delapan sembilan sepuluh sebelas'.split(' ')
 function parse(value){
   if(/^\d{1,6}$/.test(value))return Number(value)
   if(numbers.includes(value))return numbers.indexOf(value)
   if(value==='seratus')return 100
   const parts=value.split(' '), first=numbers.indexOf(parts[0]), last=numbers.indexOf(parts[2])
   if(first>=2&&first<=9&&parts[1]==='belas'&&parts.length===2)return first+10
   if(first>=2&&first<=9&&parts[1]==='puluh'&&(parts.length===2||parts.length===3&&last>0&&last<10))return first*10+Math.max(last,0)
 }
 const m=s.match(/^(?:(?:tolong|hitung|berapa|hasil|dari) )*(.+?) (tambah|ditambah|dikurangi|kurang|kali|dikali|dibagi|bagi|persen dari) (.+)$/)
 if(!m)return null
 const a=parse(m[1]),b=parse(m[3])
 if(a===undefined||b===undefined)return null
 const op=m[2],value=op==='persen dari'?a*b/100:op.includes('tambah')?a+b:op.includes('kurang')?a-b:op.includes('kali')?a*b:a/b
 return Number.isFinite(value)?a+' '+op+' '+b+' = '+Number(value.toPrecision(12)).toString().replace('.',',')+'.':'Pembagian dengan nol tidak terdefinisi.'
}
const humor=[
 'Kenapa komputer suka udara dingin? Karena kalau kepanasan, dia butuh banyak kipas dan sedikit waktu untuk berpikir.',
 'Kenapa buku matematika kelihatan murung? Karena setiap halaman penuh masalah.',
 'Kenapa programmer membawa tangga ke kantor? Katanya mau naik level.',
 'Kenapa kalender sering gugup? Hari-harinya sudah dihitung.'
]
const riddles=[
 ['Punya gigi tapi tidak bisa mengunyah. Apa itu?', 'sisir'],
 ['Punya jarum tetapi tidak bisa menjahit. Apa itu?', 'jam'],
 ['Makin banyak diambil, makin besar jadinya. Apa itu?', 'lubang']
]
function everyday(q,history,now=new Date()){
 const s=words(q), prev=history[0]?.answer||''
 if(/\b(cara|bikin|membuat|buat|belajar)\b.*\b(website|situs web|halaman web)\b/.test(s))
   return ['Buat file index.html dengan isi berikut. Buka file itu di browser. Setelah itu, gunakan CSS untuk mengatur warna dan JavaScript untuk interaksi.\n\n<!doctype html>\n<html lang="id"><title>Latihan</title><h1>Halo dunia!</h1></html>','Contoh lokal','html']
 const list=tasks(s,history.slice(0,49))
 if(list)return [list,'Daftar sesi']
 const more=/^(?:lagi|lagi dong|yang lain|satu lagi|lanjut|berikutnya)$/.test(s)
 const riddle=riddles.find(([question])=>prev.endsWith(question))
 if(riddle&&s.split(' ').length<=4&&!more){
   if([riddle[1],'jam tangan','jam dinding'].some(a=>a.startsWith(riddle[1])&&[a,'jawabannya '+a].includes(s)))return ['Benar! Jawabannya '+riddle[1]+'. Mau main lagi?','Tebakan']
   if(/^(?:nyerah|menyerah|apa|jawabannya apa|tidak tahu|gak tahu|gak tau|aku tidak tahu)$/.test(s))return ['Jawabannya '+riddle[1]+'. Mau main lagi?','Tebakan']
 }
 if(more&&humor.includes(prev))return [humor[(humor.indexOf(prev)+1)%humor.length],'Humor']
 if(more&&/Mau main lagi\?$/.test(prev)){
   const i=riddles.findIndex(([,a])=>prev.includes(' '+a+'.'))
   return [riddles[(i+1)%riddles.length][0],'Tebakan']
 }
 if(/^[a-z0-9 ]+$/.test(q)){
   const math=writtenMath(s)
   if(math)return [math,'Kalkulator']
 }
 const {label,score,margin}=classifyIntent(s)
 const strong=score>-.12&&margin>.24
 const is=(...labels)=>strong&&labels.includes(label)
 const reply=(text,...labels)=>[text,is(...labels)?'MASSIVE · '+label:'Asisten lokal']
 if(is('general_joke')&&/lucu|tawa|lelucon|humor|ketawa|ngakak|jenaka|lawak|menghibur|bercanda/.test(s)||/\b(lelucon|jokes?|lawakan|candaan|ngelawak|melucu)\b/.test(s)){
   const last=history.find(h=>humor.includes(h.answer))
   return reply(humor[(humor.indexOf(last?.answer)+1)%humor.length],'general_joke')
 }
 if(/\b(tebak tebakan|teka teki|main yuk)\b/.test(s)||is('play_game')&&/main|game|teka|catur|kuis/.test(s)){
   if(/\b(catur|kartu|monopoli)\b/.test(s))return reply('Aku bisa main tebak-tebakan lewat chat. Ketik “main tebak-tebakan” untuk mulai.','play_game')
   return reply(riddles[0][0],'play_game')
 }
 if(is('datetime_query','datetime_convert')&&/jam|pukul|waktu|hari|tanggal|bulan|tahun/.test(s)||/^(jam berapa|sekarang jam berapa|hari apa sekarang|hari ini hari apa|tanggal berapa|sekarang tanggal berapa)\b/.test(s))
   return reply(tellTime(s,now),'datetime_query','datetime_convert')
 if(is('weather_query')&&/hujan|panas|dingin|payung|mendung|cerah|suhu|salju|angin|cuaca/.test(s)||/\b(cuaca|ramalan hujan)\b/.test(s))
   return reply('Aku tidak punya akses cuaca langsung. Cek prakiraan wilayahmu di https://www.bmkg.go.id/ sebelum berangkat.','weather_query')
 if(is('news_query','qa_currency','qa_stock')&&/berita|kurs|saham|dolar|mata uang|rupiah|news/.test(s))
   return reply('Aku tidak menerima berita, kurs atau harga saham terkini. Kalau kamu punya angkanya, aku bisa membantu menghitung persentasenya.','news_query','qa_currency','qa_stock')
 if(is('alarm_query','alarm_set','alarm_remove','calendar_set','calendar_query','calendar_remove')&&/ingatkan|jadwal|agenda|rapat|kalender|alarm|acara|bangun/.test(s)||/\b(alarm|ingatkan aku|ingatkan saya)\b/.test(s))
   return reply('Aku tidak terhubung ke alarm atau kalender perangkat. Tidak ada jadwal yang berubah. Gunakan aplikasi Jam atau Kalender untuk mengatur pengingat.','alarm_query','alarm_set','alarm_remove','calendar_set','calendar_query','calendar_remove')
 const lastMovie=['The Wild Robot (2024)','Ngeri-Ngeri Sedap (2022)','The Martian (2015)'].findIndex(title=>prev.includes(title))
 if((more&&lastMovie>=0)||/\b(rekomendasi film|saran film|nonton film|nonton apa|film apa)\b/.test(s)||
    is('recommendation_movies')&&/film|bioskop|tonton|nonton|movie/.test(s)){
   const picks=['Untuk animasi penuh petualangan, coba The Wild Robot (2024). Ceritanya tentang robot yang belajar hidup bersama hewan di pulau.','Untuk komedi keluarga Indonesia, coba Ngeri-Ngeri Sedap (2022).','Kalau ingin fiksi ilmiah tentang memecahkan masalah, coba The Martian (2015).']
   return reply(picks[more?(lastMovie+1)%picks.length:/komedi|indonesia/.test(s)?1:/sains|ilmiah|angkasa/.test(s)?2:0],'recommendation_movies')
 }
 if(/\b(resep|masak apa|nasi goreng|rebus telur|merebus telur)\b/.test(s)||
    is('cooking_recipe','cooking_query')&&/\b(makanan|masak|telur|memasak|dapur|bumbu|kue|nasi|ayam|sayur|mie|mi|makan)\b/.test(s)){
   if(/nasi goreng/.test(s))return reply('Untuk satu porsi, tumis bawang sampai harum. Tambahkan satu telur dan masak sampai matang. Masukkan sepiring nasi matang, sedikit kecap dan garam, lalu aduk sampai panas merata.','cooking_recipe')
   if(/telur/.test(s))return reply('Untuk telur rebus matang, masukkan telur perlahan ke air mendidih. Rebus sekitar 10–12 menit sesuai ukuran sampai putih dan kuningnya padat, lalu dinginkan.','cooking_recipe')
   return reply('Aku punya dua resep sederhana. Coba “resep nasi goreng” atau “cara merebus telur”.','cooking_recipe','cooking_query')
 }
 if(is('lists_query','lists_createoradd','lists_remove')&&/daftar|belanja|tugas|list/.test(s))
   return reply('Aku bisa menyusun daftar sementara. Coba “tambah susu ke daftar belanja”, “lihat daftar belanja” atau “hapus susu dari daftar belanja”.',label)
 if(is('qa_maths')&&/kali|tambah|kurang|bagi|persen|hitung/.test(s))return reply('Coba tulis dua angka dan operasinya, misalnya “tujuh kali delapan” atau “20 persen dari 150”.',label)
 if(is('general_greet')&&/halo|hai|pagi|siang|malam|kabar/.test(s))return reply('Hai! Mau ngobrol, main tebak-tebakan, atau belajar sesuatu?',label)
 return null
}
function guidance(){return ['Aku bisa menjelaskan 144 topik utama dan materi tambahan Opus, merangkum teks, membuat contoh HTML, CSS, JavaScript dan Python, berhitung, membuat daftar sementara, dan main tebak-tebakan.\n\nCoba ketik “Apa bedanya RAM dan SSD?”, “Berapa 15% dari 200?” atau “Bikin aku ketawa”. Untuk gambar, Fadhips punya fitur Pixel dan Diffusion.','Panduan']}
const namePattern=/^(?:namaku|nama (?:saya|aku|gue|gw|gua)|panggil (?:aku|saya|gue|gw))(?: adalah)? ([a-z -]{1,40})$/
const slang={
 ngomong:'bicara',kocak:'lucu',ap:'apa',km:'kamu',kmu:'kamu',loe:'kamu',elo:'kamu',lu:'kamu',lo:'kamu',kau:'kamu',anda:'kamu',
 gue:'aku',gw:'aku',gua:'aku',sy:'saya',aq:'aku',ak:'aku',aj:'saja',aja:'saja',yg:'yang',dgn:'dengan',
 ama:'sama',sm:'sama',dg:'dengan',bsa:'bisa',bs:'bisa',gmn:'bagaimana',gimana:'bagaimana',
 brp:'berapa',kbr:'kabar',bgt:'banget',tau:'tahu',ksh:'kasih',thx:'thanks',makasi:'makasih',
 udah:'sudah',udahh:'sudah',nolongin:'menolong',ngga:'tidak',nggak:'tidak',ga:'tidak',gak:'tidak',
 inget:'ingat',mksd:'maksud',tuh:'itu',maen:'main',pake:'pakai',sebenernya:'sebenarnya',
 bedain:'bandingkan',bandingin:'bandingkan',membedakan:'bedanya',bedany:'bedanya',
 hitungin:'hitung',contohin:'contoh',misal:'contoh',simpel:'sederhana',bantuin:'bantu',
 dikembangin:'dikembangkan',nyiptain:'menciptakan',ceritain:'jelaskan',piton:'python'
}
function standardText(q){
 return q.toLowerCase().replace(/[a-z]+/g,word=>{
   const short=word.replace(/([a-z])\1{2,}/g,'$1').replace(/^(yaa|iyaa|dongg|sihh|makasii|haloo|hii|duluu)$/,'$1').replace(/^(ya|iya|dong|sih|makasi|halo|hi|dulu).$/,'$1')
   return Object.hasOwn(slang,short)?slang[short]:short
 })
}
// Only correct a unique long glossary word at edit distance one, including transposition.
const longWords=[...new Set(termsByLength.flatMap(x=>words(x).split(' ')).filter(x=>x.length>=5))]
function closeWord(a,b){
 if(a.length>b.length)return closeWord(b,a)
 if(b.length-a.length>1)return false
 let i=0
 while(i<a.length&&a[i]===b[i])i++
 if(a.length<b.length)return a.slice(i)===b.slice(i+1)
 return a.slice(i+1)===b.slice(i+1)||
   a[i]===b[i+1]&&a[i+1]===b[i]&&a.slice(i+2)===b.slice(i+2)
}
function topicText(q){
 const s=standardText(q)
 if(!/\b(apa|apaan|jelas\w*|arti|maksud|contoh|bedanya|bandingkan|beda|pengertian)\b/.test(s))return s
 return s.replace(/[a-z]{5,}/g,w=>{
   if(longWords.includes(w))return w
   const candidates=longWords.filter(t=>closeWord(w,t))
   return candidates.length===1?candidates[0]:w
 })
}
function paraphrase(q,history){
 const s=words(standardText(q))
 if(!s||s.split(' ').length>15||/\b(jangan|bukan|kecuali|tanpa)\b/.test(s))return null
 const found=subjects(topicText(q))
 if(found.length){
   const t=found[0]
   if(found.length===2&&/\b(beda|bedanya|perbedaan|bandingkan|vs)\b/.test(s))
     return [found.map(x=>db['apa itu '+x]).join('\n\n'),'Perbandingan lokal',found[1]]
   if(/\b(contoh|contohnya|misalnya)\b/.test(s)&&Object.hasOwn(examples,t))return [examples[t],'Contoh lokal',t]
   if(found.length===1&&/\b(apa|apaan|maksud|jelas\w*|arti|artinya|definisi)\b/.test(s)&&!/\b(pembuat|menciptakan|penemu|pencipta|siapa|fitur|kelebihan)\b/.test(s))
     return [db['apa itu '+t],'Glosarium',t]
   return null
 }
 const {label,score,margin}=classifyParaphrase(s)
 if(score<-.35||margin<.22||label==='lain')return null
 const result=text=>[text,'Parafrasa · '+label]
 if(label==='fitur'&&/\b(apa|ngapain|kemampuan\w*|fitur\w*|keahlian\w*|kelebihan\w*|fungsimu)\b/.test(s)&&/\b(kemampuan\w*|bantu|tugas\w*|jago|bisa|keahlian\w*|fitur\w*|kelebihan\w*|pintar|fungsimu)\b/.test(s))return guidance()
 if(label==='pembuat'&&/\b(kamu|fadhips|\w+mu)\b/.test(s))return result('Fadhips AI dikembangkan oleh Fadhips sebagai proyek belajar AI lokal.')
 if(label==='profil'&&!/\b(ibu|ayah|orang tua|keluarga|teman|adik|kakak|hewan|kucing|anjing|pacar|sahabat|guru|anak)\b/.test(s)&&/\b(kamu|namamu|dirimu|fadhips|ngobrol|bicara|robot)\b/.test(s))return result('Aku Fadhips, chatbot lokal untuk belajar dan ngobrol.')
 if(label==='namaku'&&/\b(namaku|nama (?:aku|saya)|aku siapa|ingat aku)\b/.test(s)){
   for(const h of history){
     const match=clean(h.q).match(namePattern)
     if(match&&!/\b(siapa|apa)\b/.test(match[1]))return result('Namamu '+match[1].replace(/\b[a-z]/g,x=>x.toUpperCase())+'.')
   }
   return result('Aku belum tahu namamu. Coba ketik “Namaku Fadhil”.')
 }
 if(label==='terima'&&/makasi|thanks|terima kasih|trims/.test(s))return result('Sama-sama! Senang bisa membantu.')
 if(label==='kabar'&&/kabar|harimu|keadaan kamu|baik baik|sehat/.test(s))return result('Kabarku baik, siap menemani kamu belajar. Bagaimana harimu?')
 if(label==='pamit'&&/jumpa|pamit|dulu|sampai|dadah|bye/.test(s))return result('Sampai jumpa! Semoga harimu menyenangkan.')
 if(label==='humor'&&/lucu|joke|ngakak|ketawa|lelucon|humor|tertawa|lawak/.test(s))return everyday('bikin aku ketawa',history)
 if(label==='tebak'&&/tebak|teka|kuis/.test(s))return result(riddles[0][0])
 if(label==='ulang'&&history[0]?.answer&&/ulang|jawaban tadi/.test(s))return [history[0].answer,'Memori sesi',history[0].topic]
 if(label==='contoh'&&/contoh|misal/.test(s)&&!/kode|buat|resep/.test(s))return conversation('contohnya',history)
 return null
}
function specificRequest(q,history){
 const s=words(standardText(q))
 const say=text=>[text,'Percakapan']
 if(/\b(jangan|tidak (?:mau|ingin|usah|perlu|suka)|berhenti)\b.*\b(lucu|ketawa|tertawa|lelucon|lawak\w*|jokes?|tebak\w*|teka|kuis|bercanda|ngakak)\b/.test(s))
   return say('Oke, kita lewati itu. Mau bahas apa?')
 if(/\b(ceritain|ceritakan|jelaskan|beri|kasih|punya|ada|buat|bikin)\b.*\b(sesuatu|hal|cerita|kisah|candaan|jokes?) (?:yang )?lucu\b/.test(s))
   return everyday('bikin aku ketawa',history)
 if(/\bsiapa\b/.test(s)&&/\b(pembuat|pengembang|pendiri|pencipta|penemu|membuat|bikin|menciptakan|dibuat|menemukan|mengembangkan)\b/.test(s)){
   const creators={
     python:'Guido van Rossum membuat Python. Versi publik pertamanya dirilis pada 1991.',
     javascript:'Brendan Eich membuat JavaScript di Netscape pada 1995.',
     git:'Linus Torvalds membuat Git pada 2005.',
     linux:'Linus Torvalds memulai pengembangan kernel Linux pada 1991.',
     html:'Tim Berners-Lee merancang HTML untuk World Wide Web.',
     gravitasi:'Isaac Newton merumuskan hukum gravitasi universal. Albert Einstein kemudian menjelaskan gravitasi melalui relativitas umum.'
   }
   const keys=subjects(topicText(q))
   if(keys.length===1&&Object.hasOwn(creators,keys[0]))return [creators[keys[0]],'Profil teknologi',keys[0]]
   if(keys.length)return say('Aku belum punya informasi pembuat yang cukup untuk menjawab pertanyaan itu.')
 }
 if(/\b(cara|bagaimana|gimana)\b.*\b(pakai|gunakan|menggunakan|memakai|jalankan|menjalankan)\b.*\bfadhips\b/.test(s))
   return say('Pilih Asisten otomatis lalu tulis pertanyaan seperti “apa itu CPU?”. Ketik “contohnya?” untuk melanjutkan. Chat HTML bisa berjalan offline. Untuk API, jalankan bash Mulai.sh dari folder ZIP yang sudah diekstrak.')
 if(/^(?:apa |apakah )?(?:kamu |fadhips )?bisa (?:bantu )?(?:(?:buat|bikin|membuat|generate) )?(?:gambar|foto|image)(?: tidak| ya)?$/.test(s))
   return say('Bisa. Di demo pilih Buat gambar untuk Pixel dan Diffusion. Keduanya berjalan di perangkat.')
 if(/^(?:apa |apakah )?(?:kamu |fadhips )?bisa (?:bantu )?(?:coding|ngoding|pemrograman|buat kode)(?: tidak| ya)?$/.test(s))
   return say('Aku bisa membuat halaman HTML serta memberi contoh kode Python, CSS, dan JavaScript. Coba “contoh fungsi Python” atau “buatkan program faktorial”.')
 if(/^(?:apa |apakah )?(?:kamu |fadhips )?bisa (?:apa (?:saja )?)?(?:pakai )?python(?: tidak| ya)?$/.test(s)||/^python bisa apa/.test(s))
   return say('Python bisa dipakai untuk mengolah data, membuat aplikasi web dan melatih model AI. Coba “contoh fungsi Python”.')
 return null
}
function asksCapabilities(q){
 const s=words(q).replace(/^(?:hai |halo |terus |jadi |kalau )/,'')
   .replace(/\b(?:km|kmu|lu|lo|anda|kalian|fadhips|kamu|kau|mu|sih|dong|nih|ya|deh|tuh|aja|saja|yang|yg|itu)\b/g,' ')
   .replace(/\s+/g,' ').trim()
 return /^(?:menu|help|bantuan|bisa apa|bisa ngapain|bisa melakukan apa|bisa bantu apa|apa bisa (?:lakukan|bantu|kerjakan|dilakukan)|apa (?:fitur|kemampuan|keahlian|kegunaan)(?:mu)?|(?:fitur|kemampuan|keahlian|kegunaan)(?:mu)? apa|daftar fitur|what can you do)$/.test(s)
}
// Match whole greeting words only. Leave numbers, operators and names intact.
function greetingBody(text){
 const prefix=/^(?:h+(?:a+|e+)l+(?:o+|u+)|h+a+i+|h+i+|h+e+[yi]+|hlo|alo+|assala+mu[’']?alaikum|sala+m|permisi|selamat\s+(?:pagi|siang|sore|malam))(?=$|[\s,.:;!?~👋🙏😊🙂])/u
 const trimStart=s=>s.replace(/^[\s,.:;!?~👋🙏😊🙂\uFE0F\u{1F3FB}-\u{1F3FF}]+/u,'')
 let rest=trimStart(text)
 if(!prefix.test(rest))return null
 while(prefix.test(rest))rest=trimStart(rest.replace(prefix,''))
 rest=trimStart(rest.replace(/^(?:fadhips(?: ai)?|bro|kak|sis|bang|min|semua|bot|guys|gan|admin|teman)(?=$|[\s,.:;!?~👋🙏😊🙂])/u,''))
 return clean(rest)
}
function userTurn(text){
 const q=clean(text)
 return greetingBody(q)||q
}
const chatData=require('./model/dialog.json')
const lessonKeys=new Map()
for(const [tag,record] of Object.entries(chatData.dialog)){
 for(const q of record.questions)lessonKeys.set(q,tag)
}
function terminalPlan(q){
 const s=q.trim().replace(/^(?:(?:tolong|coba|bisa|fadhips|bantu) )+/,'')
 if(!/^(?:terminal|jalankan|eksekusi|run|(?:buat(?:kan)?|bikin) (?:dan |lalu )?jalankan|cek versi python|python3? --version$|pwd$|ls(?: -la)?$)(?:\s|$)/.test(s))return null
 const reject=msg=>[msg,'Terminal · tidak dijalankan']
 const text=s.replace(/^(?:(?:buat(?:kan)?|bikin) (?:dan |lalu )?)?(?:terminal|jalankan|eksekusi|run)\s*(?:di terminal )?/,'').replace(/^(?:program |kode )?python (?!-)/,'').replace(/(?: di terminal| dong| ya| dengan python| pakai python)+$/,'')
 const parts=text.match(/^([a-z0-9_ -]+?)(?:\s+(-?\d+(?:[ ,]+-?\d+)*))?$/)
 const phrase=parts?.[1]?.trim()
 const action=chatData.actions.find(row=>row.slice(2).includes(phrase))
 if(!action)return reject('Aksi ini belum didukung. Coba “cek versi python”, “jalankan faktorial 6”, “jalankan urutkan 9 3 7” atau “jalankan fibonacci 8”.')
 const [id,cmd]=action
 const values=parts[2]?parts[2].split(/[ ,]+/).map(Number):[]
 if(values.some(n=>!Number.isSafeInteger(n)||Math.abs(n)>9999999))return reject('Gunakan bilangan bulat hingga tujuh digit.')
 const limit={faktorial:100,fibonacci:50,prima:9999999}[id]
 if(limit&&(values.length!==1||values[0]<0||values[0]>limit))return reject('Berikan satu bilangan bulat dari 0 hingga '+limit+'.')
 if(!limit&&(['urut','statistik'].includes(id)?values.length<1||values.length>40:values.length!==0))return reject('Periksa argumen. Urutan dan statistik menerima 1–40 bilangan.')
 const prediction=generate('jalankan '+phrase)
 if(prediction!==cmd)return reject('Perintah hasil model tidak cocok dengan tugas. Coba tulis ulang.')
 return ['Kirim dari mode Asisten untuk menjalankan tugas di Docker.','Terminal · siap',[id,values,'Transformer terverifikasi']]
}
function trainedChat(q){
 const s=words(q).replace(/^(?:kak |tolong |eh |permisi |boleh tanya |aku mau tanya )/,'').replace(/ (?:ya|dong|nih|kak|sih|bro|fadhips|deh)$/,'')
 if(!s||/\b(jangan|bukan|tidak mau|gak mau|nggak mau|ga mau)\b/.test(s))return null
 const lookup=s.match(/^(?:(?:apa (?:arti|maksud|kepanjangan)|arti|maksud|singkatan|apa itu|artinya) ([a-z]+)(?: apa)?|([a-z]+) (?:itu apa|itu maksudnya apa|artinya apa|maksudnya apa|artinya|singkatan dari apa))$/)
 const term=lookup&&(lookup[1]||lookup[2])
 let target
 if(term&&Object.hasOwn(chatData.gaul,term))target='Artinya '+chatData.gaul[term]+'.'
 const concept=s.replace(/^(?:bisa |tolong |coba )*/,'').replace(/^(?:apa itu|apa arti|apa fungsi|apa maksud|maksud|pengertian|definisi|jelasin|jelaskan|bahas|terangkan|arti) /,'').replace(/ (?:itu apa|artinya apa|apaan|sebentar|secara singkat|apa)$/,'')
 if(Object.hasOwn(chatData.ultra,concept))target=chatData.ultra[concept]
 const direct=lessonKeys.get(s)
 if(direct)target=chatData.dialog[direct].answer
 if(!target){
   // Confine generated replies to the topic indicated by the user's words.
   const clues=[
     ['D73',/\b(?:udah|sudah|udh) makan (?:siang |malam )?(?:belum|belom|blm)\b/],
     ['D93',/^(?:aku|gue|saya|gw) (?:lagi |udah |sudah )?(?:laper|lapar)(?: banget| bgt)?$/],
     ['D68',/\b(?:bantu|bantuin|tolong)\b.*\b(?:mtk|matematika)\b/],
     ['D90',/^(?:tips|cara) (?:belajar )?(?:buat |untuk )?(?:ulangan|ujian)(?: besok)?$/],
     ['D112',/^(?:cara|tips) (?:menyusun |membuat |bikin )?presentasi$/],
     ['D139',/^(?:apa saja |apa )?isi laporan mingguan$/],
     ['D18',/^(?:boleh |bisa )?(?:aku |saya |gue )?(?:mau |ingin )?curhat(?: sekarang)?$/],
     ['A199',/^pssi (?:didirikan|berdiri) kapan$|^(?:kapan|tahun berapa) (?:berdirinya |didirikannya )?pssi(?: didirikan| berdiri)?$/],
     ['A394',/^(?:apa (?:arti |itu )?|arti |jelaskan )?prolog(?: dalam drama)?(?: apa| itu apa)?$/],
     ['A597',/^(?:apa (?:arti |itu )?|arti |jelaskan )?n vocab(?: itu apa)?$/]
   ]
   const clue=clues.find(([,pattern])=>pattern.test(s))
   if(clue)target=chatData.dialog[clue[0]].answer
 }
 if(!target)return null
 const output=generate(q)
 return output===target?[output,'Transformer · sesuai materi']: [target,'Materi lokal · percakapan']
}
const classifyFollow=intentClassifier(require('./model/konteks.json'))
function contextualInput(q,history){
 if(!history.length||q.length>84||subjects(q).length||/\d{2}|[+*/@:=]|\b(?:kode|buat|bikin|hapus|cari|terminal|program|hitung|simpan|berita|terbaru|jangan|nggak usah|nama|alamat)\b/.test(q))return q
 const {label,score,margin}=classifyFollow(q)
 if(score<.05||margin<.45)return q
 const normal={contoh:'contohnya',sederhana:'jelasin lebih sederhana',arti:'maksudnya apa',pertama:'yang pertama',kedua:'yang kedua',ulang:'ulangi jawaban tadi'}
 return normal[label]||q
}
function recallTopic(q,history){
 const m=words(q).match(/^(?:kembali ke|balik ke|lanjut(?:kan)?(?: bahas)?|bahas lagi|soal|tentang) (.+?)(?: yang tadi| tadi)?(?: (contohnya|kasih contoh|beri contoh|jelaskan lagi))?$/)
 if(!m)return null
 const key=subjects(m[1])[0]
 if(!key||!topics.includes(key)||!history.some(h=>subjects(h.q).includes(key)))return null
 const sample=m[2]?.includes('contoh')
 return [sample&&examples[key]||db['apa itu '+key],'Memori sesi',key]
}
function correction(q,history){
 const s=words(q).replace(/^(?:ralat|koreksi|eh|maaf|salah|maksudku|maksud saya|sebenarnya) /,'')
 if(s!==words(q)&&/^(?:namaku|nama saya|hobiku|warna favoritku|aku tinggal di) /.test(s))return s
 const m=s.match(/^bukan ([a-z ]{1,32}) (?:tapi|melainkan|harusnya) ([a-z ]{1,32})$/)
 if(!m)return q
 for(const h of history){
   const old=words(h.q).match(/^(namaku|nama saya|hobiku|warna favoritku|aku tinggal di) (.+)$/)
   if(old&&old[2]===m[1])return old[1]+' '+m[2]
 }
 return q
}
function reason(q){
 const say=s=>[s,'Penalaran lokal']
 const order=words(q).match(/^([a-z]+) lebih (tinggi|besar|cepat|tua|berat) dari ([a-z]+) (?:dan )?\3 lebih \2 dari ([a-z]+) (?:siapa|mana) (?:yang )?paling \2$/)
 if(order){
   const [,a,prop,b,c]=order
   if(new Set([a,b,c]).size<3)return say('Pernyataan itu bertentangan. Periksa kembali urutan perbandingannya.')
   return say(a+' paling '+prop+'. '+a+' lebih '+prop+' dari '+b+', dan '+b+' lebih '+prop+' dari '+c+'. Jadi urutannya '+[a,b,c].join(' → ')+'.')
 }
 const shop=words(q).match(/^(?:aku |saya )?(?:membeli|beli) (\d{1,4}) ([a-z]+) (?:seharga |harga )?(?:rp )?(\d{1,8}) (?:per buah|satuannya|per item|masing masing|satunya) (?:lalu )?(?:bayar|dibayar|membayar) (?:dengan )?(?:rp )?(\d{1,10}) (?:berapa )?(?:kembalian|kembaliannya|sisanya)(?: berapa)?$/)
 if(shop){
   const [,n,item,p,money]=shop,total=n*p,left=money-total
   return say('Total '+item+' = '+n+' × '+p+' = '+total+'.\n'+money+' − '+total+' = '+left+'.\n'+(left<0?'Masih kurang Rp':'Kembalian Rp')+Math.abs(left).toLocaleString('id-ID')+'.')
 }
 const expr=q.replace(/^(?:(?:tolong|berapa|hitung|hitungkan|jelaskan|hasil dari) )+/,'').replace(/ (?:pakai cara|dengan cara|langkah demi langkah|beserta caranya)$/,'').replace(/×|x/g,'*').replace(/÷/g,'/').replace(/,/g,'.')
 if(!/^[\d.+*/()\s-]{1,140}$/.test(expr)||!/[0-9]/.test(expr)||!(/[()]/.test(expr)||(expr.match(/[+*/-]/g)||[]).length>=2||/pakai cara|dengan cara|langkah demi langkah|beserta caranya/.test(q)))return null
 const tokens=expr.match(/\d+(?:\.\d+)?|[()+*/-]/g)||[]
 const steps=[]
 let i=0
 const fmt=n=>String(Number(n.toPrecision(12))).replace('.',',')
 function parse(min=0){
   let t=tokens[i++],v
   if(t==='('){v=parse();if(tokens[i++]!==')')throw Error()}
   else if(t==='-')v=-parse(3)
   else if(t&&/^\d/.test(t)&&t.length<=12)v=Number(t)
   else throw Error()
   while(i<tokens.length){
     const op=tokens[i],rank={'+':1,'-':1,'*':2,'/':2}[op]||0
     if(rank<=min)break
     i++
     const r=parse(rank)
     if(op==='/'&&r===0)throw Error('nol')
     const next=op==='+'?v+r:op==='-'?v-r:op==='*'?v*r:v/r
     if(!Number.isFinite(next)||Math.abs(next)>1e12)throw Error()
     steps.push(fmt(v)+' '+op+' '+fmt(r)+' = '+fmt(next))
     v=next
   }
   return v
 }
 try{
   if(tokens.join('')!==expr.replace(/\s/g,''))throw Error()
   const n=parse()
   if(i!==tokens.length||!steps.length)throw Error()
   return say(steps.map((x,j)=>(j+1)+'. '+x).join('\n')+'\nHasilnya '+fmt(n)+'.')
 }catch(e){return say(e.message==='nol'?'Pembagian dengan nol tidak terdefinisi.':'Periksa angka, operator dan tanda kurung. Gunakan angka hingga 12 digit.')}
}
function amendCode(raw,history){
 const m=raw.trim().match(/^(?:tolong )?(?:perbaiki|betulkan|benerin|fix|ubah|edit)\s+(?:kode\s+)?(python|javascript|html|css|php|typescript|sql)(?:\s+(?:ini|tadi))?(?:\s+ganti\s+"([^"\n]+)"\s+(?:jadi|menjadi|dengan)\s+"([^"\n]*)")?\s*(?:[:\n]([\s\S]*))?$/i)
 if(!m)return null
 const lang=m[1].toLowerCase(),before=(m[4]||history[0]?.answer||'').trim()
 if(!before||before.length>8000)return ['Tempel kode hingga 8.000 karakter setelah tanda titik dua.','Klarifikasi']
 let body=before
 if(m[2])body=body.split(m[2]).join(m[3])
 else if(lang==='python')body=before.replace(/^(\s*(?:if|elif|def|class|for|while) [^#:\n]+|\s*else)\s*$/gm,'$1:').replace(/^(\s*)pritn\(/gm,'$1print(')
 else if(lang==='javascript'||lang==='typescript')body=before.replace(/\b(?:consle|consol)\.log\(/g,'console.log(')
 else if(lang==='html')body=before.replace(/<(h[1-6])>([^<>]*)<\/h[1-6]>/gi,'<$1>$2</$1>')
 if(body===before)return ['Belum menemukan koreksi yang pasti. Coba perintah seperti Ubah Python ganti "lama" jadi "baru" lalu tempel kode setelah titik dua.','Klarifikasi']
 return [body,'Edit lokal · '+(({python:'Python',javascript:'JavaScript',typescript:'TypeScript'})[lang] || lang.toUpperCase()),lang]
}

const coder=require('./model/coder.json')
let codeWeights
function decodeCode(keys){
 const width=coder.shapes[0][1],start=coder.context*width
 if(!codeWeights){
   const params=coder.weights.map(s=>{
     const raw=atob(s),data=new Uint8Array(raw.length)
     for(let i=0;i<raw.length;i++)data[i]=raw.charCodeAt(i)
     return new Float32Array(data.buffer)
   })
   // Store the hidden projections by input column. ReLU zeros cost no multiply.
   for(const layer of [3,5]){
     const [rows,cols]=coder.shapes[layer],src=params[layer],dst=new Float32Array(src.length)
     for(let i=0;i<rows;i++)for(let j=0;j<cols;j++)dst[j*rows+i]=src[i*cols+j]
     params[layer]=dst
   }
   codeWeights={params,cache:new Map()}
 }
 const {params:[embedding,w1,b1,w2,b2,w3,b3],cache}=codeWeights
 const windowIds=new Uint16Array(coder.context)
 const a=new Float32Array(b1.length),b=new Float32Array(b2.length),scores=new Float32Array(b3.length)
 const initial=new Float64Array(b1),sums=new Float64Array(b1.length)
 const cols=start+coder.features.length
 coder.features.forEach((f,j)=>{
   if(keys.includes(f))for(let i=0;i<a.length;i++)initial[i]+=4*w1[i*cols+start+j]
 })
 function hidden(){
   sums.set(initial)
   for(let t=0;t<windowIds.length;t++){
     const token=windowIds[t],id=t*coder.tokens.length+token
     let projection=cache.get(id)
     if(!projection){
       // Each position/token pair always contributes the same linear projection.
       projection=new Float64Array(a.length)
       for(let i=0;i<a.length;i++){
         let v=0
         for(let j=0;j<width;j++)v+=embedding[token*width+j]*w1[i*cols+t*width+j]
         projection[i]=v
       }
       cache.set(id,projection)
     }
     for(let i=0;i<a.length;i++)sums[i]+=projection[i]
   }
   for(let i=0;i<a.length;i++)a[i]=Math.max(0,sums[i])
 }
 function project(input,w,bias,out,relu){
   const n=out.length
   sums.set(bias)
   for(let j=0;j<input.length;j++){
     const v=input[j]
     if(v===0)continue
     const k=j*n
     for(let i=0;i<n;i++)sums[i]+=v*w[k+i]
   }
   for(let i=0;i<n;i++)out[i]=relu?Math.max(0,sums[i]):sums[i]
 }
 let text=''
 for(let step=0;step<384;step++){
   hidden()
   project(a,w2,b2,b,true)
   project(b,w3,b3,scores,false)
   let best=0
   for(let i=1;i<scores.length;i++)if(scores[i]>scores[best])best=i
   if(best===1)return text
   if(best<3)return ''
   text+=coder.tokens[best]
   windowIds.copyWithin(0,1)
   windowIds[windowIds.length-1]=best
 }
 return ''
}
// Resolve request features only. The decoder supplies every output token.
function codeRequest(q,history,only=false){
 const s=words(q)
 const last=history[0]?.answer||''
 // A previous program supplies only recognised task features, never executable input.
 const prevLoop=last.match(/^for i in range\(([012]), (\d+) \+ 1, ([12])\):/)||
   last.match(/^for \(let i = ([012]); i <= (\d+); i \+= ([12])\)/)
 const prevOp=last.match(/^(?:def|function) (tambah|kurang|kali|bagi)\(a, b\)/)
 const change=(prevLoop||prevOp)&&/^(?:(?:tolong|sekarang|coba|kalau|ubah|ganti|buat|bikin|pakai|pake|ke|jadi|versi|dalam|yang|hanya|angka|sampai|hingga|batasnya|bilangan|dong|saja|dari|bahasa|js|javascript|python|genap|ganjil|tambah|kurang|kali|bagi|\d+) )*(?:javascript|js|python|genap|ganjil|tambah|kurang|kali|bagi|aja|saja|dong|\d+)$/.test(s)
 const edit=/^(?:(?:tolong|coba|terus|lalu|sekarang) )*(?:tambah(?:kan|in)?|kasih|pakai|pake|ubah|ganti|beri|buat jadi|bikin jadi|jadikan|hapus|hilangkan)\b/.test(s)&&last.startsWith('<!doctype html>')&&/\b(?:css|style|desain|tombol|button|javascript|js|form|formulir|warna|biru|hijau|merah|hitam|ungu|jingga|interaktif|input|profil|produk)\b/.test(s)
 const html=edit||/\b(?:html5?|halaman web|website|situs web|landing page|(?:buat|buatkan|bikin|kode) web)\b/.test(s)
 const code=/\b(?:php|typescript|sql|kode|koding|coding|source code|script|skrip|code|program|python|css|javascript|js)\b/.test(s)
 const action=/\b(?:buat(?:kan|in)?|bikin(?:kan|in)?|tulis(?:kan|in)?|berikan|kasih|contoh|minta|generate|create|make)\b/.test(s)
 const ask=text=>[text,'Klarifikasi']
 const help=()=>ask('Fitur itu belum tersedia di JavaScript. Coba pakai Python.')
 if(!only&&!edit&&!change&& !/^(?:sql|php|typescript) /.test(s)){
   if(!html&&!code||!action&&!/^(?:kode|contoh|program|script) /.test(s))return null
   if(/^(?:apa|siapa|kenapa|mengapa|cari|carikan|telusuri|jelaskan|jalankan|eksekusi|run|cek)\b|\b(?:jalankan|berita|kode pos|kode negara|kode morse|kode promo|kode etik|kode otp)\b/.test(s))return null
 }
 if(/\b(?:game|login|database|toko|ecommerce|backend|api|chatbot|dashboard|scraping|bot|kalkulator|aplikasi|server|animasi|navbar|gambar|video)\b/.test(s))
   return ask('Proyek itu belum didukung model kode. Mau contoh HTML dengan formulir nama atau fungsi hitung Python?')
 const colors={biru:'#174ea6',merah:'#ac2332',hijau:'#06705d',ungu:'#673ab7',hitam:'#181818',jingga:'#bc4500'}
 const chosen=s.split(' ').find(w=>Object.hasOwn(colors,w))
 const prev=edit?last:''
 const color=chosen||Object.keys(colors).find(c=>prev.includes(colors[c]))||'hijau'
 function emit(language,...keys){
   const output=decodeCode([language.toLowerCase(),...keys])
   if(!output)return ask('Model belum menuntaskan kode. Coba permintaan lebih sederhana.')
   return [output,'Model kode · '+language,language.toLowerCase()]
 }
 if(html){
   const remove=/\b(?:hapus|hilangkan|tanpa)\b/.test(s)
   const ui=/\b(?:form|formulir|input)\b/.test(s)?'form':/\b(?:tombol|button|javascript|js|interaktif)\b/.test(s)?'tombol':''
   const control=ui?(remove?'':ui):prev.includes('<form>')?'form':prev.includes('<button')?'tombol':''
   const style=chosen||/\b(?:css|warna|berwarna|desain|style|styling|modern|cantik|bagus|keren|rapi)\b/.test(s)?!remove:prev.includes('<style>')
   const topic=s.match(/\b(profil|produk|belajar)\b/)?.[1]||prev.match(/<h1>(Profil|Produk|Belajar)/)?.[1].toLowerCase()||'halo'
   return emit('HTML',topic,style?color:'',control)
 }
 if(/\bcss\b/.test(s))return emit('CSS',color)
 const py=/\bpython\b/.test(s)
 const special=/\bphp\b/.test(s)?'PHP':/\btypescript\b/.test(s)?'TypeScript':null
 if(/\bsql\b/.test(s)){
   const table=s.match(/\b(siswa|buku|produk|pelanggan)\b/)?.[1]
   if(!table||/\b(hapus|ubah|update|delete|insert|join|where|drop)\b/.test(s))return ask('Coba SELECT untuk tabel siswa, buku, produk, atau pelanggan. Aku hanya mendukung contoh baca data.')
   return emit('SQL',table,/jumlah|count|hitung/.test(s)?'jumlah':/urut|order/.test(s)?'urut':/nama/.test(s)?'nama':'semua')
 }
 const js=/\b(?:javascript|js)\b/.test(s)||change&&!py&&/^(?:function|for \()/.test(last)
 const lang=special||(js?'JavaScript':'Python')
 const loop=change&&prevLoop||/\b(?:perulangan|loop|looping|ulangi|ganjil|genap|deret)\b/.test(s)
 if(loop){
   const numbers=s.match(/\d+/g)||[]
   const n=numbers.at(-1)||change&&prevLoop?.[2]||'5'
   const prior=change&&prevLoop?(prevLoop[1]==='0'?'nol':prevLoop[3]==='1'?'loop':prevLoop[1]==='2'?'genap':'ganjil'):'loop'
   const task=s.includes('genap')?'genap':s.includes('ganjil')?'ganjil':numbers.length>1&&numbers[0]==='0'?'nol':prior
   if(!['3','5','7','8','10','12','15','20'].includes(n)||numbers.length>2||numbers.length===2&&!['0','1'].includes(numbers[0]))
     return ask('Pilih batas akhir 3, 5, 7, 8, 10, 12, 15 atau 20, dimulai dari 0 atau 1.')
   const result=emit(lang,task,n)
   if(!result[0].includes(lang!=='Python'?'<= '+n+';':', '+n+' + 1'))return ask('Hasil model belum sesuai batas yang diminta. Coba angka lain.')
   return result
 }
 for(const [pat,key] of [[/penjumlahan|tambah|jumlahkan/,'tambah'],[/kurang/,'kurang'],[/perkalian|kali/,'kali'],[/bagi/,'bagi']])
   if(pat.test(s))return emit(lang,key)
 for(const [pat,key] of [[/faktorial/,'faktorial'],[/rata rata/,'rata'],[/luas persegi/,'persegi'],[/input/,'input'],[/binary search|pencarian biner/,'biner'],[/urut|sorting/,'urut'],[/json/,'json']])
   if(pat.test(s))return (js||special)?help():emit('Python',key)
 if(change&&prevOp)return emit(lang,prevOp[1])
 if(/\b(?:fungsi|function)\b/.test(s)&&(js||py||special))return emit(lang,'tambah')
 if((js||py||special)&&(/\b(?:sederhana|dasar|simple|simpel|hello|halo|pemula|mudah)\b/.test(s)||s.split(' ').length<=4))return emit(lang,'halo')
 if(!only&&/\b(?:cetak|print) (?:halo|hello world)\b/.test(s))return null
 return ask('Mau membuat apa dan pakai bahasa apa? Aku bisa membantu dengan HTML, CSS, Python, dan JavaScript dasar.')
}
function selectedSubject(q,history){
 const pick=s=>words(s).match(/^(?:(?:kalau|kalo|terus|lalu|jelaskan|jelasin|contoh|contohnya|maksud) )*yang (pertama|kedua|ke 2|ke 1|terakhir)(?: itu| apa| gimana| dong| contohnya| apa contohnya| aja| ya)*$/)
 const m=pick(q)
 if(!m)return null
 for(const item of history.slice(0,50)){
   if(item.image||item.web||item.mode==='raw'||/Catatan pribadi|Bacaan lokal|Terminal/.test(item.source||''))break
   if(pick(item.q)||/^(?:contohnya|kasih contoh|oke|sip|makasih|terima kasih)$/.test(words(item.q)))continue
   const keys=subjects(item.q).filter(k=>topics.includes(k))
   if(keys.length<2)break
   const key=keys[m[1]==='terakhir'?keys.length-1:/pertama|1/.test(m[1])?0:1]
   const example=/contoh/.test(q)
   if(example&&!examples[key])return ['Aku belum punya contoh untuk '+key+'.','Klarifikasi']
   return [example?examples[key]:db['apa itu '+key],'Konteks percakapan',key]
 }
 return ['Sebutkan dulu dua topik yang ingin kamu bandingkan.','Klarifikasi']
}

// Resolve an elliptical question to one public lesson, without feeding the transcript to the model.
function lessonTurn(q,history){
 const request=s=>words(s).replace(/^(?:(?:terus|kalau|lalu|bisa|tolong|coba|kasih|beri|berikan|minta) )+/,'').replace(/(?: dong| ya| sih| deh| kak)+$/,'')
 const type=s=>/^(?:contoh(?:nya)?(?: apa| gimana| seperti apa| dalam kehidupan sehari hari)?|misalnya)$/.test(s)?'contoh':
   /^(?:maksudnya|artinya|maksudnya apa|artinya apa|apa artinya|apa maksudnya|jelaskan lagi|jelasin lagi|jelaskan ulang|definisinya apa)$/.test(s)?'arti':null
 const kind=type(request(q))
 if(!kind)return null
 for(const [index,item] of history.slice(0,50).entries()){
   if(item.image||item.web||item.mode==='raw'||/Catatan pribadi|Bacaan lokal|Terminal/.test(item.source||''))break
   const chosen=selectedSubject(item.q,history.slice(index+1,50))
   if(chosen?.[2])return [kind==='contoh'?examples[chosen[2]]||chosen[0]:db['apa itu '+chosen[2]],'Konteks percakapan',chosen[2]]
   const prev=request(item.q)
   if(type(prev)||/^(?:oke|ok|makasih|sip|terima kasih)$/.test(prev))continue
   const lesson=chatData.opus.find(([,a,b])=>[a,b].some(t=>(' '+prev+' ').includes(' '+t+' ')))
   const keys=subjects(item.q)
   if(!lesson&&keys.length>1)return ['Maksudmu '+keys.join(' atau ')+'?','Klarifikasi']
   const key=lesson?.[1]||item.topic||keys[0]
   if(!lesson&&!topics.includes(key))return kind==='contoh'?['Contoh untuk topik apa?','Klarifikasi']:null
   const [desc,sample]=lesson?lesson.slice(3):[db['apa itu '+key],examples[key]]
   const reference=kind==='contoh'?sample:desc
   if(!reference)break
   if(lesson||Object.hasOwn(materi,key)){
     const prompt='apa itu '+key+'\n'+(kind==='contoh'?'contohnya?':'apa artinya?')
     const output=generate(prompt)
     if(output===reference||kind==='arti'&&output===desc.split('. ')[0].replace(/\.$/,'')+'.')
       return [output,'Transformer · konteks terverifikasi',key]
   }
   return [reference,'Konteks percakapan',key]
 }
 return null
}
function additionalLesson(q,history){
 const phrase=words(q).replace(/^(?:(?:kak|tolong|coba|bisa|apa itu|apa arti|apa bedanya|apa beda|perbedaan|bedanya|jelaskan|jelasin|bahas|contoh|contohnya|kasih contoh|bagaimana cara kerja|apa fungsi|apa|maksud) )+/,'').replace(/(?: itu apa| dong| ya| sih| untuk pemula)+$/,'')
 const follow=/^(?:contoh(?:nya)?|misalnya|kasih contoh|beri contoh|contoh lain|jelasin lebih sederhana)(?: dong| ya| lagi)*$/.test(words(q))
 const key=follow&&history[0]?words(history[0].q):words(q)
 const entry=chatData.opus.find(([,a,b])=>[a,b].some(t=>follow?(' '+key+' ').includes(' '+t+' '):phrase===t))
 if(!entry)return null
 const [ids,,,explain,example]=entry
 return [follow||/\bcontoh(?:nya)?\b/.test(q)?example:explain,'Materi lokal · adaptasi Opus '+ids]
}
const classifyTask=intentClassifier(require('./model/paham.json'))
const reader=require('./model/baca.json')
function salience(sentences){
 const sets=sentences.map(s=>new Set(s.toLowerCase().match(/[a-z0-9]+/g)||[]))
 const counts=new Map(),n=sets.length
 for(const set of sets)for(const w of set)counts.set(w,(counts.get(w)||0)+1)
 return sets.map((set,i)=>{
   let shared=0
   for(const w of set)shared+=counts.get(w)-1
   const f=[i/Math.max(1,n-1),+(i===0),+(i===n-1),Math.min(set.size,50)/50,
    shared/Math.max(1,set.size*(n-1)),+sentences[i].includes('?'),+/\d/.test(sentences[i]),Math.min(n,30)/30]
   return reader.b.reduce((sum,b,j)=>sum+reader.out[j]*Math.max(0,f.reduce((v,x,k)=>v+x*reader.w[k][j],b)),reader.bias)
 })
}
function documentBody(raw){
 const m=raw.trim().match(/^([^:\n]{2,96})[:\n]\s*([\s\S]+)/)
 if(!m)return null
 const head=words(m[1])
 if(/\b(?:jangan|cari|internet|kode|terminal)\b/.test(head))return null
 const pred=classifyTask(head)
 if(/\b(?:ringkas(?:kan|in|an)?|rangkum(?:kan|in|an)?|ambil inti|berdasarkan teks|simpulkan|persingkat|poin utama)\b/.test(head)||
    pred.label==='ringkas'&&pred.margin>.6)return m[2]
 return null
}
function passageQuestion(q){
 return /^(?:lalu |terus |kalau )?(?:siapa|apa|di mana|dimana|kapan|berapa|bagaimana|mengapa|kenapa)\b/.test(q)&&!/\b(?:terbaru|internet|hari ini|cuaca|kamu|namaku|kode)\b/.test(q)
}
function readPassage(raw,history){
 let input=documentBody(raw)
 const source='Bacaan lokal · kutipan'
 if(!input&&passageQuestion(words(raw))){
   for(const h of history.slice(0,8)){
     const prev=documentBody(h.original||h.q)
     if(prev){
       const text=prev.split(/\s+pertanyaan\s*:/i)[0]
       const shared=words(raw).split(' ').some(w=>w.length>3&&words(text).split(' ').includes(w))
       if(!shared&&!/\b\w+nya\b|teks tadi|bacaan tadi|^(siapa|kapan|di mana|berapa)$/.test(words(raw)))break
       input=text+'\nPertanyaan: '+raw
       break
     }
     if(!passageQuestion(words(h.q))||h.source&&!h.source.startsWith('Bacaan lokal'))break
   }
 }
 if(!input)return null
 const [body,query]=input.split(/(?:\s+|^)pertanyaan\s*:\s*/i,2)
 const sentences=body.trim().split(/(?<=[.!?])\s+|[\r\n]+/).filter(Boolean)
 const scores=query?[]:salience(sentences)
 const stop=new Set('yang dan pada dari dengan untuk dalam atau ada ini itu apa siapa berapa apakah di mana dimana bagaimana kapan mengapa adalah telah juga bisa sebagai ke oleh saat teks tadi bacaan'.split(' '))
 const terms=t=>words(t).split(' ').map(w=>w.replace(/^(.{3,})nya$/,'$1').replace(/^(memenangkan|pemenang|menang)$/,'juara')).filter(w=>w.length>1&&!stop.has(w))
 const wanted=new Set(terms(query||''))
 const rank=sentences.map((text,i)=>{
   const keys=new Set(terms(text))
   let sum=0
   for(const w of keys)if(wanted.has(w))sum++
   return {text,i,score:query?sum/Math.sqrt(4+keys.size):scores[i]}
 }).sort((a,b)=>b.score-a.score)
 if(!rank.length||query&&!rank[0].score)return ['Saya tidak menemukan kalimat yang cocok dalam teks ini.',source]
 const seen=new Set()
 const chosen=rank.filter(({text})=>!seen.has(text)&&seen.add(text)).slice(0,query?1:3).sort((a,b)=>a.i-b.i)
 return [chosen.map(({text})=>text.length>700?text.slice(0,697)+'…':text).join('\n\n'),source]
}
// Reviewed abbreviations from LorthGyu and additional local variants.
function expandShort(text){
 const forms={pgn:'ingin',sm:'sama',udh:'sudah',aja:'saja',ga:'tidak',gk:'tidak',gmn:'bagaimana',blm:'belum',pengen:'ingin',lg:'lagi',bgt:'banget',yg:'yang',gw:'saya',gue:'saya',dr:'dari',aku:'saya'}
 return text.replace(/\b[a-z]+\b/gi,w=>Object.hasOwn(forms,w.toLowerCase())?forms[w.toLowerCase()]:w)
}
function inferRequest(q,history){
 const s=words(q)
 if(!s||/\b(?:jangan|tidak usah|gak usah|cari|terminal|jalankan|eksekusi|berita|terbaru|tanpa kode|apa itu|definisi|pengertian|kenapa|mengapa|jelaskan|jelasin)\b/.test(s))return null
 const {label,margin}=classifyTask(expandShort(s).slice(0,190))
 if(/\b(?:cerita|curhat|dengerin)\b/.test(s)&&(label==='cerita'||classifyTask(s.slice(0,190)).label==='cerita')&&!/\b(?:buat|tulis|bikin|dongeng|lucu|tentang)\b/.test(s))
   return ['Boleh, aku mendengarkan. Kamu mau mulai cerita dari bagian mana?','Percakapan']
 if(label==='lelah'&&/\b(?:capek|lelah|kecapean)\b/.test(s))
   return ['Kedengarannya kamu lelah. Coba istirahat sebentar. Kalau mau cerita, bagian mana yang paling berat?','Percakapan']
 if((label==='hitung'||/\b(?:punya|masing masing|awalnya)\b/.test(s))&&/\b(?:berapa|sisanya|totalnya)\b/.test(s)&&!/[.,]\d|-\s*\d|[+*/%]|\b(?:ribu|juta|persen|tidak|belum|bukan)\b/.test(q)){
   const nums=s.match(/\b\d+\b/g)||[]
   const ops=[/\b(?:masing masing|tiap|setiap)\b/,/\b(?:kasih|memberi|berikan|diberikan|hilang|menjual|terjual|dimakan)\b/,/\b(?:beli|membeli|dapat|mendapat|ditambah|menerima)\b/]
   const hits=ops.map(r=>r.test(s))
   if(nums.length===2&&hits.filter(Boolean).length===1&&nums.every(n=>n.length<=6)){
     const [a,b]=nums.map(Number),op=hits.indexOf(true)
     if(op!==1||a>=b)return [a+[' × ',' − ',' + '][op]+b+' = '+[a*b,a-b,a+b][op]+'.','Penalaran lokal']
   }
   if(nums.length>=2)return ['Bisa jelaskan jumlah awal dan apa yang berubah? Aku belum yakin operasi hitungnya.','Klarifikasi']
 }
 const webPage=/\b(?:web|website|laman|html|html5)\b/.test(s)
 const lang=/\b(?:python|js|javascript|css|php|typescript|sql)\b/.test(s)
 if((webPage||lang)&&/\b(?:pengen|ingin|butuh|pengin|mau|write|show|need|want|punya|tampilkan|nampilin|tampilin|ajari|pelajari|pelajarin|liat|lihat)\b/.test(s)&&
    !/\b(?:tahu|tau|sejarah|kenal|install|instal|unduh|download|cara kerja|arti|beda|apakah|siapa|kapan|kenapa|belajar)\b/.test(s)&&
    (label==='coding'||label==='belajar'||/\b(?:genap|ganjil|profil|tombolnya|odd|even|halaman|laman|page)\b/.test(s))){
   const task=s.replace(/\bodd\b/g,'ganjil').replace(/\beven\b/g,'genap').replace(/\btombolnya\b/g,'tombol').replace(/\bprofile\b/g,'profil')
   return codeRequest('buat kode '+(webPage?'html ':'')+task,history)
 }
 if(label==='coding'&&margin>1&&/^(?:write|create|implement|generate) (?:a |an )?(?:function|program|script)\b/.test(s)&&!lang&&!webPage)
   return ['Mau memakai Python atau JavaScript? Sebutkan juga tugas programnya.','Klarifikasi']
 return null
}
function answer(q,history,mode,onChunk,original=q){
 history=history.slice(0,50)
 if(q.length>900&&encode(q).length>maxPrompt)return ['Masukan terlalu panjang. Batasnya 4.093 token. Tiga posisi lain disediakan untuk kontrol dan awal jawaban.','Batas konteks']
 if(mode!=='raw'){
   const edited=amendCode(original,history)
   if(edited)return edited
 }
 if(mode==='code')return codeRequest(q,history,true)
 if(mode==='raw')return [generate(q,onChunk),'Transformer']

 const rewrite=original.match(/^(?:tolong )?(?:ubah (?:jadi|ke)(?: bahasa)? (?:baku|formal)|bakukan|rapikan kalimat)\s*[:\n]\s*([\s\S]+)/i)
 if(rewrite){
   const edited=expandShort(rewrite[1].trim())
   return [edited.charAt(0).toUpperCase()+edited.slice(1),'Edit lokal · singkatan']
 }
 const passage=readPassage(original,history)
 if(passage)return passage
 if(q.length>900)return ['Gunakan “Ringkas teks: …” atau “Berdasarkan teks: … Pertanyaan: …” untuk membaca dokumen lokal.','Bacaan lokal']
 const body=greetingBody(q)
 if(body!==null){
   if(!body)return [/assala+mu/.test(q)?'Waalaikumsalam! Mau ngobrol atau ada yang ingin kamu pelajari?':'Halo! Mau ngobrol atau ada yang ingin kamu pelajari?','Sapaan']
   if(/^(lagi|kembali)$/.test(body))return [db.halo,'Sapaan']
   q=body
 }
 if(/^(?:ulangi|ulangi jawaban tadi|jawaban tadi apa|apa jawaban sebelumnya)$/.test(q)&&history[0]?.answer)return [history[0].answer,'Memori sesi',history[0].topic]
 const claim=q.match(/^(?:(?:cek|apakah|benarkah) )?([0-9.,+*/()×÷x -]{3,120})\s*=\s*(-?\d+(?:[.,]\d+)?)(?: benar)?$/)
 if(claim){
   const proof=reason(claim[1].trim()+' pakai cara')
   const value=proof?.[0].match(/Hasilnya (-?[\d,]+)\.$/)?.[1]
   if(value)return [(value.replace(',','.')*1===Number(claim[2].replace(',','.'))?'Benar.':'Hasil itu belum tepat.')+'\n'+proof[0],'Penalaran lokal']
   return proof||['Belum dapat memeriksa persamaan itu.','Klarifikasi']
 }
 const math=reason(q)
 if(math)return math
 const recalled=recallTopic(q,history)
 if(recalled)return recalled
 q=correction(q,history)
 if(/\b(?:jangan|tidak usah|gak usah|ga usah)\s+(?:buat\w*|tulis\w*|bikin\w*)\b/.test(q)&&/\b(?:kode|python|html|javascript|program)\b/.test(q))
   return ['Baik, aku tidak akan membuat kode. Bagian mana yang ingin kamu pahami?','Klarifikasi']
 const codeResult=codeRequest(q,history)
 if(codeResult)return codeResult
 const inferred=inferRequest(q,history)
 if(inferred)return inferred
 if(history.length&&/^(?:lebih )?(?:gampang|mudah|simpel)nya(?: gimana)?(?: dong)?$/.test(q))q='jelasin lebih sederhana'
 if(/^yang (?:satu|lain)nya(?: lagi| gimana| dong)*$/.test(q)&&history.length)
   q=/kedua|ke 2/.test(history[0].q)?'yang pertama':'yang kedua'
 const related=contextTurn(q,history)
 if(related){
   if(related[1]==='Konteks web'&&mode==='local')return [related[3].startsWith('kalender ')?related[0]:'Mode Lokal saja tidak mengirim pencarian ke internet.','Lokal saja']
   return related
 }
 history=history.slice(0,50).map((h,i,arr)=>({...h,q:correction(userTurn(h.q),arr.slice(i+1))}))
 if(history.length&&!/^(?:yang |contohnya|jelas|ulangi|apa itu|siapa|kamu|namaku|hobi)/.test(q)){
   q=contextualInput(q,history)
   if(q==='ulangi jawaban tadi'&&history[0]?.answer)return [history[0].answer,'Memori sesi',history[0].topic]
 }
 if(/\bparameter(?:nya)?\b/.test(q)&&/\b(?:fadhips|kamu|modelmu|model ini)\b/.test(q)&&/\b(?:berapa|jumlah|punya)\b/.test(q))
   return ['Fadhips Medium di ZIP punya 26.745.216 parameter dalam delapan lapisan, konteks 8.192 token dan kosakata 16.384 entri. Transformer ringan punya 5.228.400 parameter dalam lima lapisan, konteks 4.096 token dan kosakata 8.192 entri. Model kode punya 2.945.477 parameter tersendiri. Model gambar dihitung terpisah.','Profil lokal']
 const lesson=selectedSubject(q,history)||lessonTurn(q,history)||additionalLesson(q,history)
 if(lesson)return lesson
 if(/^(?:tolong |coba |bisa )?(?:jelas(?:in|kan) |terangkan |pakai |pake )?(?:yang )?(?:lebih (?:sederhana|gampang|mudah)|bahasa (?:sederhana|awam)|versi (?:singkat|simpel))(?: dong| lagi| ya)?$/.test(q)){
   const key=history.map(h=>h.topic||subjects(h.q).at(-1)).find(t=>topics.includes(t))
   if(!key)return ['Topik apa yang mau disederhanakan?','Percakapan']
   const simple={cpu:'CPU mengatur dan menjalankan perintah komputer satu per satu atau dalam beberapa kelompok.',gpu:'GPU mengerjakan banyak hitungan serupa sekaligus, misalnya untuk mewarnai piksel gambar.',ram:'RAM seperti meja kerja. Makin luas mejanya, makin banyak hal yang bisa dibuka bersamaan.',ssd:'SSD seperti lemari. Isinya tetap disimpan saat laptop mati.',transformer:'Transformer membaca hubungan antarkata lalu menebak potongan kata berikutnya.',parameter:'Parameter itu angka yang berubah saat AI berlatih. Angka ini memengaruhi jawaban yang dipilih AI.'}
   return [simple[key]||examples[key]||db['apa itu '+key].split('. ')[0],'Konteks percakapan',key]
 }
 const plan=terminalPlan(q)
 if(plan)return plan
 const trained=trainedChat(q)
 if(trained)return trained
 const specific=specificRequest(q,history)
 if(specific)return specific
 if(asksCapabilities(q))return guidance()

 for(let t of [q,...history.map(m=>clean(m.q))]){
  let r=t.match(namePattern)
  if(r&&/\b(siapa|apa)\b/.test(r[1]))continue
  if(r&&(t===q||/^(siapa namaku|siapa nama saya|siapa nama aku|ingat namaku)$/.test(q)))return ['Namamu '+r[1].replace(/\b[a-z]/g,x=>x.toUpperCase())+'.','Memori sesi']
 }
 if(/^(ulangi|ulangi jawaban tadi|jelaskan lagi)$/.test(q)&&history[0])return [history[0].answer,'Memori sesi',history[0].topic]
 let mathText=standardText(q).replace(/ (?:dong|ya|sih)$/,"")
 const next=mathText.match(/^(?:(?:terus|lalu|kemudian|sekarang|hasilnya|kalau|kalo) )*(tambah(?:kan)?|ditambah|kurang(?:i)?|dikurangi|kali(?:kan)?|dikali|bagi|dibagi|modulo|[+*/x%])\s*(-?\d{1,8}(?:[.,]\d+)?)$/)
 if(next){
   const last=history[0]?.answer?.match(/^Hasilnya (-?\d{1,8}(?:[.,]\d+)?)\.$/)
   if(!last)return ['Angka awalnya berapa?','Klarifikasi']
   const op=({tambahkan:'tambah',kurangi:'kurang',kalikan:'kali'})[next[1]]||next[1]
   mathText=last[1]+' '+op+' '+next[2]
 }
 let calc=mathText.match(/^(?:(?:berapa|hitung) )?(-?\d{1,8}(?:[.,]\d+)?)\s*(tambah|ditambah|kurang|dikurangi|kali|dikali|bagi|dibagi|modulo|[+*/x%\-])\s*(-?\d{1,8}(?:[.,]\d+)?)$/)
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
 const extra=(!Object.hasOwn(db,q)||q.startsWith('apa itu '))&&conversation(q,history)
 if(extra)return extra
 let key=q.replace(/^(?:apa itu|apa arti|apa yang dimaksud dengan|aku mau tahu tentang|jelaskan tentang|tolong jelaskan|jelaskan|apa pengertian|bisa jelaskan|apa maksud|bagaimana dengan|kalau|apa fungsi dari|apa sih|apa artinya|contoh kode|contoh|buatkan contoh|kasih contoh|beri contoh) /,'').replace(/ (itu apa|itu apa sih|dong|di python)$/,'')
 if(/^(contohnya|contohnya apa|kasih contoh|beri contoh|contoh dong)$/.test(q))key=history.find(m=>m.topic)?.topic
 if(q.includes('contoh')&&Object.hasOwn(examples,key))return [examples[key],'Contoh lokal',key]
 if(Object.hasOwn(materi,key)&&Object.hasOwn(db,q))return [db[q],'Materi lokal',key]
 if(Object.hasOwn(db,q)){
 let s=generate(q)
 return [db[q],s===db[q]?'Transformer · sesuai acuan':'Acuan lokal',topics.includes(key)?key:null]
 }
 if(topics.includes(key))return [db['apa itu '+key],'Glosarium',key]
 if(/^(?:makasih|terima kasih|thanks)(?: banyak)?(?: ya)?(?: fadhips)?$/.test(q))return ['Sama-sama!','Sapaan']
 if(/^(?:bagaimana |gimana )?(?:apa )?kabar(?:mu| kamu)?(?: hari ini)?$/.test(q))return ['Aku siap belajar bersama kamu!','Sapaan']
 if(/^(?:siapa namamu|nama kamu siapa)(?: fadhips)?$/.test(q))return ['Namaku Fadhips.','Profil lokal']
 if(/^(?:halo |hai )?(?:siapa (?:kamu|namamu)|kamu (?:ini )?siapa)(?: fadhips)?$/.test(q))return ['Aku Fadhips, chatbot kecil untuk belajar AI.','Profil lokal']
 if(/^(?:cetak|tampilkan|print) (halo|hello world) di python$/.test(q))return ['Gunakan print("'+(q.includes('hello')?'Hello world':'Halo')+'") di Python.','Contoh Python']
 if(/^(?:(?:buatkan|beri|kasih|tulis) )?(?:contoh )?(?:kode |program )?(?:cetak|print|tampilkan) (?:halo|hello world)(?: di python)?$/.test(q))return [q.includes('hello')?'print("Hello world")':'print("Halo")','Contoh Python']
 if(/^(halo|hai|hei|pagi|malam|siang|sore)( fadhips)?$/.test(q))return ['Halo! Mau mencoba Python atau Studio media?','Sapaan']
 const similar=paraphrase(q,history)
 if(similar)return similar
 const daily=everyday(q,history)
 if(daily)return daily
 let predicted=predictTopic(q)
 if(predicted)return [db['apa itu '+predicted],'Prediksi topik · glosarium',predicted]
 return ['Aku belum mengenali pertanyaan itu. Bisa sebutkan topik dan tujuanmu? Misalnya “beda RAM dan SSD” atau “contoh fotosintesis”.','Bantuan']
}

module.exports = {classifyTask,classifyFollow,decodeCode,contextTurn,calendarRequest,clean, answer, topics, encode, subjects, classifyIntent, classifyParaphrase, standardText, greetingBody}
