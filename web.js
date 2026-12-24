// Shared by the standalone page and Node. Only fixed search providers are contacted.
const fadWeb=(()=>{
 const agent='FadhipsAI/3.0 (https://github.com/Fadhips/Fadhips-AI)'
 function query(text){
   const q=typeof text==='string'?text.trim().replace(/\s+/g,' '):''
   if(!q||q.length>250)throw Error('Tulis kata pencarian sepanjang 1–250 karakter.')
   if(/(?:fdh_|foto_|sk-|ghp_|github_pat_)[\w-]{12,}|(?:password|kata sandi|api[_ ]?key)\s*[:=]/i.test(q))throw Error('Hapus kredensial sebelum mencari.')
   return q
 }
 // Only the resolved query goes to providers. Never serialize chat history.
 function automatic(text,local){
   const source=local?.[1]||''
   if(/^(Model kode|Edit lokal|Penalaran lokal|Koreksi)/.test(source))return null
   if(source==='Konteks web')return local[3]||null
   if(source==='Kalender lokal'||source==='Klarifikasi'||source==='Lokal saja')return null
   if(source.startsWith('Bacaan lokal')||source.startsWith('Terminal ·')||source==='Catatan pribadi'||source==='Memori sesi'||source==='Daftar sesi')return null
   let q=text.trim()
   if(!q||q.length>250||/[\n@{}<>]|https?:|www\.|\d{7}|(?:\d[ .-]*){9}/i.test(q))return null
   try{query(q)}catch{return null}
   if(/\b(offline|lokal saja|tanpa internet|jangan|nggak usah|tidak usah|rahasia|pribadi|password|sandi|pin|token akses|api[ _-]?key|otp|nik|ktp|rekening|email|alamat rumah|nomor hp|nomor telepon|telepon saya|kartu kredit|akun|diagnosis|gejala|namaku|rumahku|keluargaku|temanku|lokasiku|pacarku|nomorku|ibuku|ayahku)\b/i.test(q))return null
   q=q.replace(/^(?:h+(?:a+|e+)l+o+|hai|hi|hey)[, !.]+/i,'')
      .replace(/^(?:tolong |coba |mohon |boleh |bisa |bantu |kamu |dong )+/i,'')
   q=q.replace(/^(?:(?:aku|saya|gue|gw) (?:mau|ingin|pengen) (?:tahu|tau|belajar|tanya)|(?:kasih|beri) (?:tahu|tau) (?:aku|saya)|(?:bisa )?jelas(?:kan|in) (?:ke |buat )?(?:aku|saya)) (?:tentang )?/i,'')
   const explicit=/^(?:cari(?:kan|in)?|telusuri|cek di internet|search|googling)\s+/i.test(q)
   q=q.replace(/^(?:cari(?:kan|in)?|telusuri|cek di internet|search|googling)\s+(?:(?:di internet|di web|info(?:rmasi)?|tentang|untuk saya|untuk aku)\s+)*/i,'')
      .replace(/(?:\s+(?:dong|ya|sih|nih|deh|kak|di internet|di web))*[?!.]*$/i,'').trim()
   if(!q||/\b(aku|saya|kami|gue|gw|gua|kamu|anda|lu|lo|kmu|kita|curhat|namamu|diriku|kabar(mu)?|hobi|kenalan)\b/i.test(q))return null
   if(/^(?:jam berapa|sekarang jam|tanggal berapa|hari ini hari apa|hari apa sekarang|pukul berapa)\b/i.test(q)||/Kalkulator|Konversi|datetime_|Sapaan|Profil lokal|Tebakan|Humor|Panduan|Parafrasa/.test(source)&&!explicit)return null
   if(!explicit&&(/^(?:kamu|anda|lu|lo)\b/i.test(text.trim())||/\b(?:nomorku|alamatku|sekolahku|gajiku|pekerjaanku|identitasku|kondisiku|catatanku|mimpiku|tinggalku|dataku|sandi|kredensial|kode verifikasi|paspor|no ktp|no rekening|whatsapp|kunci pribadi)\b/i.test(q)))return null
   const live=/\b(terbaru|terkini|berita|hari ini|besok|kemarin|saat ini|sekarang|harga|cuaca|prakiraan|kurs|skor|klasemen|jadwal pertandingan|update terbaru|ramalan|tren|rilis terbaru)\b/i.test(q)
   // A bare topic is searchable too. Keep short conversational replies and sensitive strings local.
   if(!explicit&&(/^(?:ok(?:e+y?)?|sip|ya+|iya+|tidak|gak|ga|gk|nggak|gak tau|h+m+|wkwk\w*|haha\w*|tes(?:t)?|lanjut(?:kan)?|lagi|kenapa|apa|siapa|bagaimana|gimana|gimana caranya|bagaimana caranya|kok bisa|terus|contohnya|jelasin lagi|makasih|bingung|maaf|mantap|oh+|ah+|hai|halo|bro|sudah|udah|belum)(?: (?:deh|dong|ya|kak|bro|sih|aja|bang|lagi|makasih))*$/i.test(q)||!/[a-z\p{L}]{2}/iu.test(q)))return null
   if(/\b(?:bearer|secret|token rahasia|private key|alamat|nomor|surel|hpku|kartu identitas|nama lengkap|nama asli|lahirku|catatan|punyaku|milikku|domisili|nikahku|ibu saya|no hp|no wa|wa saya|no telp|sakitku)\b|(?:[\w-]{25,})|(?:\d{1,3}\.){3}\d{1,3}|[\\=\x60]/i.test(q))return null
   const fact=/^(?:(?:apa|siapa|kapan|dimana|mengapa|berapa|bagaimana|kenapa)(?:kah)?|di mana|jelas(?:kan|in)|informasi|info|sejarah|lokasi|profil|spesifikasi|rekomendasi|pengertian|cara|gimana|ibukota|ibu kota|gunung|danau|negara|presiden|hasil pertandingan)\s+/i.test(q)
   const specific=/\b(spesifikasi|tahun berapa|siapakah|kapan|siapa|di mana|dimana|berapa tinggi|berapa luas|jumlah penduduk|sejarah|pendiri|penemu|rilis)\b/i.test(q)
   const noLocal=source==='Bantuan'||/belum punya informasi|tidak menerima berita|tidak punya akses cuaca/i.test(local?.[0]||'')
   const weak=/glosarium|materi lokal|prediksi topik/i.test(source)
   const detail=/\b(?:cara|tutorial|instal\w*|pasang|mengatasi|penyebab|manfaat|kelebihan|kekurangan|dampak|alasan|sebutkan|mengapa|kenapa|gimana|langkah|berapa|rekomendasi|contoh penerapan)\b/i.test(q)
   if(!(explicit||live||noLocal||weak&&(detail||specific&&fact)))return null
   if(!explicit&&/^(?:apa|berapa|siapa|kenapa|bagaimana) (?:itu|ini|tadi|lagi|ya|saja|maksudnya|contohnya)$/i.test(q))return null
   return q
 }
 function safeLink(raw){
   try{
     let u=new URL(raw,'https://duckduckgo.com/')
     if(u.hostname==='duckduckgo.com'&&u.pathname==='/l/')u=new URL(u.searchParams.get('uddg'))
     if(!/^https?:$/.test(u.protocol)||u.username||u.password||u.hostname==='duckduckgo.com'||u.href.length>2048)return null
     return u.href
   }catch{return null}
 }
 function plain(html){
   const entities={amp:'&',quot:'"',apos:"'",lt:'<',gt:'>',nbsp:' '}
   return html.replace(/<[^>]*>/g,'').replace(/&(#x[\da-f]+|#\d+|amp|quot|apos|lt|gt|nbsp);/gi,(_,k)=>{
     if(k[0]!=='#')return entities[k.toLowerCase()]
     const n=k[1]==='x'?parseInt(k.slice(2),16):Number(k.slice(1))
     return n>0&&n<=0x10ffff?String.fromCodePoint(n):''
   }).replace(/\s+/g,' ').trim()
 }
 function parseResults(html){
   const items=[]
   for(const part of html.split('class="result__a"').slice(1,12)){
     const href=part.match(/^[^>]*href="([^"]+)"/)?.[1]
     if(!href)continue
     const url=safeLink(plain(href))
     const title=plain(part.match(/^[^>]*>([\s\S]*?)<\/a>/)?.[1]||'')
     const snippet=plain(part.match(/class="result__snippet"[^>]*>([\s\S]*?)<\/a>/)?.[1]||'')
     if(url&&title&&snippet&&!items.some(x=>x.url===url))items.push({title:title.slice(0,150),url,snippet:snippet.slice(0,380),provider:'DuckDuckGo'})
   }
   return items
 }
 async function read(url){
   const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),9500)
   try{
     const headers=typeof window==='undefined'?{'User-Agent':agent}:{}
     const response=await fetch(url,{headers,signal:controller.signal,redirect:'error',credentials:'omit',referrerPolicy:'no-referrer'})
     if(response.status!==200)throw Error('Penyedia tidak tersedia')
     const decoder=new TextDecoder()
     let bytes=0,html=''
     const reader=response.body.getReader()
     while(true){
       const {done,value}=await reader.read()
       if(done)break
       bytes+=value.length
       if(bytes>1500000){controller.abort();throw Error('Respons terlalu besar')}
       html+=decoder.decode(value,{stream:true})
     }
     return html+decoder.decode()
   }finally{clearTimeout(timer)}
 }
 const detailQuery=/^(?:lokasi|tahun berdiri|pendiri|biaya|sejarah|jurusan) (.+)$/i
 async function wiki(q){
   const url=new URL('https://id.wikipedia.org/w/api.php')
   const topic=q.match(detailQuery)?.[1]||q.replace(/^(?:tolong )?(?:cari(?:kan)? (?:info(?:rmasi)? (?:tentang )?)?|apa itu |siapa itu |siapakah |jelaskan (?:tentang )?)/i,'').replace(/\?+$/,'')||q
   url.search=new URLSearchParams({origin:'*',format:'json',action:'query',generator:'search',gsrsearch:topic,gsrlimit:'3',prop:'extracts',exchars:'4200',explaintext:'1',exlimit:'3',formatversion:'2'})
   const json=JSON.parse(await read(url))
   if(json.error)throw Error('Wikipedia tidak tersedia')
   return (json.query?.pages||[]).sort((a,b)=>a.index-b.index).filter(p=>p.extract?.trim()&&p.pageid>0).map(p=>({
     title:p.title,url:'https://id.wikipedia.org/?curid='+Number(p.pageid),provider:'Wikipedia Indonesia · CC BY-SA',
     snippet:p.extract.trim().replace(/\s+/g,' ').slice(0,4200)+(p.extract.length>4200?'…':'')
   }))
 }
 function ranked(q,entries){
   const tokens=s=>s.toLowerCase().match(/[a-z0-9]+/g)||[]
   const skip=new Set('apa itu yang adalah siapa kapan berapa di ke dari dengan dan bagaimana mengapa kenapa dimana mana tolong jelaskan carikan cari informasi tentang ini terbaru saat hari sekarang berita dong ya apakah berapakah siapakah'.split(' '))
   const keys=[...new Set(tokens(q).filter(k=>!skip.has(k)))]
   const focus=q.match(detailQuery)?.[1]
   if(focus){
     const required=tokens(focus).filter(k=>!skip.has(k))
     entries=entries.filter(e=>{
       const have=new Set(tokens(e.title+' '+e.snippet))
       return required.every(k=>have.has(k))
     })
   }
   function relevance(text){
     const set=new Set(tokens(text))
     return keys.filter(k=>set.has(k)).length
   }
   const sorted=entries.map(e=>({...e,match:relevance(e.title+' '+e.snippet),direct:relevance(e.title)}))
     .filter(e=>!keys.length||e.match>0)
     .sort((a,b)=>b.match-a.match||b.direct-a.direct)
   if(!sorted.length)return []
   return sorted.filter(e=>e.match>=Math.max(0,sorted[0].match-1)&&
     (sorted[0].direct<2||e.direct>0||e.match===keys.length))
     .map(({title,url,snippet,provider})=>({title,url,snippet,provider}))
 }
 function quote(q,sources){
   const first=sources[0]
   const chunks=first.snippet.split(/(?<=[.!?])\s+/)
   const terms=q.toLowerCase().split(/[^a-z0-9]+/).filter(k=>k.length>3)
   const grade=t=>(/^lokasi /i.test(q)&&/terletak|berlokasi|berada di|beralamat/i.test(t)?10:0)+terms.reduce((n,k)=>n+(t.toLowerCase().includes(k)?(first.title.toLowerCase().includes(k)?1:3):0),0)
   const sentence=chunks.filter(t=>t.length>=24&&!t.endsWith('…')).sort((a,b)=>grade(b)-grade(a))[0]||first.snippet
   return sentence.length>300?sentence.slice(0,297)+'…':sentence
 }
 // Only fetch public documentation on fixed HTTPS origins, never arbitrary search URLs.
 async function enrich(source){
   try{
     const u=new URL(source.url)
     if(u.protocol!=='https:'||u.port||u.username||u.password||u.search||
       !['developer.mozilla.org','docs.python.org','www.php.net','www.typescriptlang.org','www.postgresql.org'].includes(u.hostname))return source
     const html=await read(u)
     const body=(html.match(/<main\b[^>]*>([\s\S]*?)<\/main>/i)?.[1]||html).replace(/<(script|style|nav|header|footer)\b[^>]*>[\s\S]*?<\/\1>/gi,' ')
     const paragraphs=Array.from(body.matchAll(/<p\b[^>]*>([\s\S]*?)<\/p>/gi),m=>plain(m[1]).replace(/\s+/g,' ').trim()).filter(s=>s.length>45)
     if(paragraphs.length)return {...source,snippet:paragraphs.join(' ').slice(0,4200),provider:u.hostname+' · isi halaman'}
   }catch{}
   return source
 }
 function digest(q,sources){
   const entries=[],seen=new Set()
   for(const [i,source] of sources.entries()){
     const sentence=quote(q,[source]),normalized=sentence.toLowerCase().replace(/[^a-z0-9 ]/g,'')
     const words=new Set(normalized.split(' ').filter(w=>w.length>3))
     if(!words.size||[...words].filter(w=>seen.has(w)).length/words.size>.78)continue
     entries.push({citation:i+1,sentence})
     for(const w of words)seen.add(w)
     if(entries.length===3)break
   }
   if(!entries.length)entries.push({citation:1,sentence:quote(q,sources)})
   const values=entries.map(e=>e.sentence.match(/\b(?:19|20)\d\d\b/g)||[])
   const warning=values.length>1&&values[0].length===1&&values.slice(1).some(a=>a.length===1&&a[0]!==values[0][0])
   const summary=entries.map(e=>'“'+e.sentence+'” ['+e.citation+']').join('\n\n')
   return {summary,warning:warning?'Kutipan menyebut tahun berbeda. Periksa apakah peristiwanya sama.':'',answer:entries[0].sentence}
 }
 async function search(text,wide=false){
   const q=query(text)
   const jobs=[wiki(q)]
   if(wide)jobs.push(read('https://html.duckduckgo.com/html/?q='+encodeURIComponent(q)).then(parseResults))
   const replies=await Promise.allSettled(jobs)
   const [encyclopedia=[],web=[]]=replies.map(r=>ranked(q,r.value||[]))
   const fresh=/\b(terbaru|terkini|hari ini|sekarang|berita|harga|cuaca|skor|kemarin|besok)\b/i.test(q)
   const matches=web.filter(x=>!encyclopedia.length||!new URL(x.url).hostname.endsWith('.wikipedia.org'))
   let sources=(fresh?matches.concat(encyclopedia):encyclopedia.slice(0,1).concat(matches,encyclopedia.slice(1))).slice(0,4)
   const calendar=q.match(/^kalender (\d{1,2} [a-z]+ \d{4}) hari apa$/i)
   if(calendar){
     const date=calendar[1].toLowerCase()
     sources=web.concat(encyclopedia).filter(x=>(x.title+' '+x.snippet).toLowerCase().includes(date)).slice(0,4)
     if(!sources.length&&replies.some(r=>r.status==='fulfilled'))throw Error('Tidak ada sumber yang menyebut tanggal tersebut. Jawaban hari dihitung dari kalender lokal.')
   }
   if(!sources.length&&replies.every(r=>r.status==='rejected'&&
     ['ENETUNREACH','EAI_AGAIN','ENOTFOUND','EHOSTUNREACH','ENETDOWN'].includes(r.reason?.cause?.code)))
     throw Error('Internet tidak terjangkau. Periksa koneksi internet atau DNS lalu coba lagi. Chat lokal tetap tersedia.')
   if(!sources.length)throw Error(replies.some(r=>r.status==='rejected')?'Pencarian gagal. Periksa koneksi internet atau coba lagi saat penyedia tersedia. Chat lokal tetap bisa digunakan.':'Tidak ada hasil. Coba kata kunci yang lebih singkat.')
   if(wide&&!calendar)sources=await Promise.all(sources.map((s,i)=>i<3&&s.provider==='DuckDuckGo'?enrich(s):s))
   const {summary,answer,warning}=digest(q,sources)
   sources=sources.map(s=>({...s,snippet:s.snippet.length>450?quote(q,[s]):s.snippet}))
   const note=[warning,wide&&!web.length?'Hasil web umum tidak tersedia. Hanya Wikipedia yang berhasil dimuat.':'',fresh?'Periksa tanggal pada sumber. Cuplikan ini belum tentu terbaru.':''].filter(Boolean).join(' ')
   return {answer,summary,sources,note,retrieved_at:new Date().toISOString()}
 }
 return {automatic,query,search,parseResults,safeLink,ranked,quote,digest}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=fadWeb
