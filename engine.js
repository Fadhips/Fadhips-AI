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
 'sd turbo':'sd turbo','node js':'node.js','nodejs':'node.js','js':'javascript','alamat ip':'ip address',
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
 if(/^(?:kamu bisa apa|apa saja yang bisa kamu lakukan|bantuan|help|menu)$/.test(s))return say('Coba “bedanya RAM dan SSD”, “berapa 15% dari 200”, “aku mau belajar Python”, atau “apa itu GitHub” lalu “contohnya?”.')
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
 const previous=()=>history.map(h=>h.topic||subjects(h.q)[0]).find(t=>topics.includes(t))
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
 if(/^(?:buatkan |contoh |kode |program |python |cara )/.test(q)){
 const snippets={'faktorial':'import math\nprint(math.factorial(5))','ganjil':'for n in range(1, 11, 2):\n    print(n)','genap':'for n in range(2, 11, 2):\n    print(n)','luas persegi':'sisi = 5\nprint(sisi ** 2)','rata-rata':'nilai = [75, 80, 90]\nprint(sum(nilai) / len(nilai))','input':'nama = input("Nama kamu? ")\nprint("Halo", nama)','penjumlahan':'a, b = 3, 5\nprint(a + b)','perulangan':examples.loop}
 for(let [k,v] of Object.entries(snippets))if(q.includes(k))return [v,'Contoh Python']
 }
 if(/^(halo|hai|hei|pagi|malam|siang|sore)( fadhips)?$/.test(q))return ['Halo! Mau mencoba Python atau Studio media?','Sapaan']
 if(/^(bantuan|kamu bisa apa|apa yang bisa kamu lakukan)$/.test(q))return ['Aku bisa menjelaskan dasar AI dan Python, menghitung dua angka, dan memberi contoh kode. Coba “apa itu loop?” lalu “contohnya?”.','Panduan']
 let predicted=predictTopic(q)
 if(predicted)return [db['apa itu '+predicted],'Prediksi topik · glosarium',predicted]
 return ['Aku belum mengenali pertanyaan itu. Bisa sebutkan topik dan tujuanmu? Misalnya “beda RAM dan SSD” atau “contoh fotosintesis”.','Bantuan']
}

module.exports = {clean, answer, topics, encode, subjects}
