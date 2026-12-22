// Pustaka bersama untuk browser dan server. Foto sumber berupa atlas RGB 2 x 2.
const Editorial=(()=>{
 const titles=['Satin merah','Neon biru','Beludru hijau','Linen senja']
 const styles=['alami','hangat','dingin','monokrom']
 function classify(q){
  const text=q.normalize('NFKC').toLowerCase().replace(/[\u200B-\u200D\uFEFF]/g,'')
  const has=re=>re.test(text)
  if(has(/\b(horor|horror|gore|berdarah|sadis|telanjang|tanpa busana|bugil|porno\w*|seks|seksual|sex|explicit|naked|nude\w*|nudity|topless|xxx|erotis|vulgar)\b/))return 'blocked'
  if(has(/\b(nsfw|18\s*plus|dewasa|sensual|sexy|seksi|lingerie|editorial|glamor|glamour|boudoir|bikini|adult|satin merah|neon biru|beludru hijau|linen senja)\b|18\s*\+/))return 'adult'
  return 'general'
 }
 function recipe(prompt,seed){
  const s=prompt.toLowerCase()
  if(classify(s)==='blocked'||/\b(anak|remaja|pelajar|sekolah|gadis kecil|minor|teen\w*|kid\w*|child\w*|bayi|bocil|muda|young|siswi|siswa|underage)\b|\b(?:[0-9]|1[0-7])\s*(?:tahun|yo|years? old|thn)\b/.test(s))throw Error('Kategori ini hanya menyediakan potret editorial orang dewasa berpakaian lengkap.')
  const i=titles.findIndex(t=>s.includes(t.toLowerCase()))
  const subject=i>=0?i:/hijau|taman|beludru/.test(s)?2:/senja|linen|pantai/.test(s)?3:/pria|lelaki|neon|biru/.test(s)?1:0
  const style=styles.find(k=>s.includes(k))||(/hitam putih/.test(s)?'monokrom':'alami')
  return {subject,style,seed,title:titles[subject],label:'NSFW · 18+',source:'preset',closeup:/close[- ]?up|dekat/.test(s)}
 }
 function draw(raw,r,size){
  let state=r.seed>>>0
  const rand=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296}
  const curve=rand()*.13-.065, dx=rand(),dy=rand()
  const w=Math.floor((r.closeup?487:570)+rand()*46)
  const x0=r.subject%2*627+5+dx*(617-w)
  const y0=(r.subject>>1)*627+5+(r.closeup?.35+dy*.32:dy*.45)*(617-w)
  const temp=r.style==='hangat'?1:r.style==='dingin'?-1:0
  const img=new Uint32Array(size*size)
  const channel=v=>Math.max(0,Math.min(255,Math.round(v)))
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
   const sx=x0+x*w/size,sy=y0+y*w/size,tx=sx%1,ty=sy%1
   const start=(Math.floor(sy)*1254+Math.floor(sx))*3
   const factor=1+curve-.22*((x/size-.5)**2+(y/size-.45)**2)
   const src=c=>{
    let i=start+c
    return ((raw[i]*(1-tx)+raw[i+3]*tx)*(1-ty)+(raw[i+3762]*(1-tx)+raw[i+3765]*tx)*ty)*factor
   }
   let red=src(0),g=src(1),b=src(2)
   if(r.style==='monokrom')red=g=b=red*.26+g*.64+b*.10
   img[y*size+x]=(channel(red*(1+temp*.12)+temp*4)<<16)|(channel(g)<<8)|channel(b*(1-temp*.17)-temp*4)
  }
  return img
 }
 return {recipe,classify,draw,titles,styles}
})()
if(typeof module!=='undefined')module.exports=Editorial
