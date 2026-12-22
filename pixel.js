// Fadhips Pixel • decoder sprite + komposisi lanskap 128 × 128.
const Pixel=(()=>{
 const diffusion=require('./diffusion')
 const net=require('./model/pixel.json')
 const layers=net.weights.map(([dims,scale,s])=>Float32Array.from(atob(s),c=>((c.charCodeAt(0)<<24)>>24)*scale))
 function decode(k,a,b){
  let x=[...net.names.map((_,i)=>Number(i===k)),a,b]
  for(let l=0;l<6;l+=2){
   const w=layers[l]
   x=layers[l+1].map((v,i)=>{
    for(let j=0;j<x.length;j++)v+=w[i*x.length+j]*x[j]
    return l===4?v:Math.max(v,0)
   })
  }
  return Array.from({length:1024},(_,i)=>{
   let top=0
   for(let j=1;j<7;j++)if(x[i*7+j]>x[i*7+top])top=j
   return top
  })
 }
 const themes={
 malam:'100f38 413d92 d395ba fff6c3 665596 483d80 252956 141837 182755 4477b0 91ebea',
 senja:'462d71 c45273 ffc575 fff5ad b05b75 844971 4e3561 211e40 643965 ec8170 ffce78',
 pagi:'427fbe f4bdb8 ffe9a7 ffffdf 9793b8 637dab 285c78 142f50 2e7592 7acdc8 ffe0aa',
 siang:'1368aa 52badd b4f0e0 fffbd3 66adc2 3e8ca1 106271 103a4c 167ba0 46d9ce bffafa',
 aurora:'070e32 174876 69eac6 edfff3 437896 2e557b 163756 101932 193961 4c97ac 80f8cd'
 }
 const aliases=['kucing|cat|kitten','kelinci|rabbit|bunny','rumah|cabin|house|pondok','roket|rocket','jamur|mushroom','perahu|kapal|boat|sailboat','mercusuar|lighthouse','kastel|istana|castle|benteng']
 const colors={merah:'ed4858',biru:'418bff',kuning:'ffca4a',hijau:'4cba72',ungu:'995ddd',pink:'ff84b0',jingga:'ff953c',oranye:'ff953c',hitam:'343148',putih:'fff7ec',cokelat:'ab653e'}
 const rgb=s=>parseInt(s,16)
 const mix=(a,b,t)=>{
  t=Math.min(1,Math.max(0,t))
  let out=0
  for(let n of [0,8,16])out|=Math.round(((a>>n)&255)*(1-t)+((b>>n)&255)*t)<<n
  return out
 }
 function parse(prompt){
  let s=prompt.trim().toLowerCase().replace(/[^a-z0-9]+/g,' ')
  const has=pattern=>new RegExp('(?:^| )('+pattern+')(?: |$)').test(s)
  const old=aliases.findIndex(has)
  const label=old<0?diffusion.id(s):-1
  const k=label<0?old:label+8
  const theme=has('aurora')?'aurora':has('malam|bintang|bulan|night|moon|angkasa|galaksi')?'malam':has('senja|sore|sunset|terbenam')?'senja':has('pagi|fajar|sunrise|terbit')?'pagi':has('siang|cerah|day')?'siang':[3,10,12,15,17].includes(k)?'malam':'senja'
  const forest=has('hutan|pinus|forest|pohon'), sea=has('pantai|laut|ocean|beach|sea'), mountain=has('gunung|pegunungan|mountain|bukit'),city=has('kota|city|gedung')
  if(k<0&&!forest&&!sea&&!mountain&&!city&&!has('danau|lake|pemandangan|lanskap|landscape|aurora|langit|lembah'))throw Error('Pilih satu objek atau latar yang didukung, misalnya “kucing di tepi danau saat senja”.')
  return {k,theme,forest,sea,mountain,city,snow:has('salju|snow'),lake:has('danau|lake'),color:Object.keys(colors).find(has),object:diffusion.names[label]||net.names[k]||'lanskap',engine:label>=0?'fadhips-diffusion':'fadhips-pixel',label}
 }
 function render(prompt,seed){
  let info=parse(prompt)
  let {k,theme,forest,sea,mountain,city,snow,lake,color}=info
  let state=seed>>>0
  const rand=()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296}
  const pick=(a,b)=>a+Math.floor(rand()*(b-a+1)),noise=()=>2*rand()-1
  const night=theme==='malam'||theme==='aurora'
  const water=k===11||sea||lake||k===5||k===6||(!forest&&!city&&k!==3)
  const [sky,mid,fog,sun,far,hill,pine,ink,deep,blue,shine]=themes[theme].split(' ').map(rgb)
  const pixels=new Uint32Array(128*128)
  function dot(x,y,c){
   x=Math.round(x);y=Math.round(y)
   if(x>=0&&x<128&&y>=0&&y<128)pixels[y*128+x]=c
  }
  function rect(x,y,w,h,c){for(let j=0;j<h;j++)for(let i=0;i<w;i++)dot(x+i,y+j,c)}
  function disk(x,y,r,c){
   for(let j=-r;j<=r;j++){let m=Math.floor(Math.sqrt(r*r-j*j));rect(x-m,y+j,m*2+1,1,c)}
  }
  const sx=k>=8?pick(94,108):pick(77,100),sy=k>=8?pick(20,29):pick(24,43),radius=pick(10,16)
  for(let y=0;y<128;y++)for(let x=0;x<128;x++){
   let t=Math.floor((y+rand()*.8)/2)*2/78
   let c=t<.62?mix(sky,mid,t/.62):mix(mid,fog,(t-.62)/.38)
   if(theme==='aurora'){
    const h=27+9*Math.sin(x/18)+6*Math.sin(x/10)
    c=mix(c,shine,.65*Math.max(0,1-Math.abs(y-h)/22)**2*(.6+.4*rand()))
   }
   let d=Math.hypot(x-sx,y-sy)
   dot(x,y,mix(c,sun,d<=radius?1:d<=radius+3?.38:d<=radius+7?.23:d<=radius+12?.12:0))
  }
  if(night)for(let i=0;i<165;i++){
   let x=pick(0,127),y=pick(0,60)
   if(Math.hypot(x-sx,y-sy)<radius+2)continue
   if(i%18===0){rect(x-1,y,3,1,sun);rect(x,y-1,1,3,sun)}
   else dot(x,y,mix(sky,sun,rand()))
  }
  for(let j=0;j<(night?6:14);j++){
   let x=pick(-12,130),y=pick(9,60),w=pick(7,26)
   for(let i=0;i<w;i++){
    let h=Math.round((Math.sin(i*7/w)*1.2+2.5+noise()*.35)*Math.sin(i*Math.PI/w)*w/15)
    rect(x+i,y-h,1,h,mix(mid,sun,night?.12:.42));dot(x+i,y,mix(fog,sun,.48))
   }
   rect(x-5,y+2,w*.45,1,mix(fog,mid,.4))
  }
  const horizon=80
  function tree(x,y,h,c){
   rect(x,y-h,1,h,c)
   for(let j=1;j<h*.87;j++){
    let w=Math.floor(j*.26*(.65+.35*(j%4)/3))
    rect(x-w,y-h+j,w*2+1,1,c)
    if(snow&&j%4===2)rect(x-w,y-h+j,w,1,mix(c,sun,.65))
   }
  }
  if(!sea||mountain)for(let l=0;l<3;l++){
   let phase=rand()*7,rough=0
   for(let x=0;x<128;x++){
    rough=rough*.86+noise()*1.6
    let y=Math.round(50+13*l+rough+(mountain?14:8)*Math.sin(x/14+phase)+5*Math.sin(x/6+phase))
    if(l===2)y=Math.min(80,Math.round(78+rough+3*Math.sin(x/11)))
    let c=[far,hill,pine][l]
    rect(x,y,1,horizon-y,c)
    if(snow&&l===0&&y<46)rect(x,y,1,Math.ceil((46-y)*.5+rand()*2),mix(sun,far,.38))
    if(l===2&&rand()<.55)tree(x,y+1,pick(3,10),c)
   }
  }
  if(city)for(let x=0;x<128;){
   let w=pick(4,11),h=pick(10,44),y=horizon-h,c=rand()>.5?hill:pine
   rect(x,y,w,h,c);rect(x+2,y-2,w-3,2,c)
   for(let i=1;i<w-1;i+=2)for(let j=3;j<h-1;j+=3)if(rand()<.42)dot(x+i,y+j,sun)
   x+=w+1
  }
  if(water){
   for(let y=horizon;y<128;y++){
    let base=mix(blue,deep,(y-horizon)/37)
    rect(0,y,128,1,base)
    for(let i=0;i<23;i++){
     let x=pick(0,127)
     rect(x,y,pick(1,8),1,mix(base,rand()<.5?ink:shine,rand()*.36))
    }
    let w=4+(y-horizon)*.4
    for(let i=0;i<3;i++)rect(sx+noise()*w-3,y,pick(1,9),1,mix(base,sun,rand()*.9))
   }
  }else rect(0,horizon,128,48,pine)
  const flip=rand()<.5
  const ground=(x)=>Math.round((water?100:89)+4*Math.sin(x/18)+(water?Math.max(x-72,0)*.38:0))
  if(k!==5&&k!==11){
   for(let x=0;x<128;x++){
    let y=ground(x)
    rect(x,y,1,128-y,ink)
    for(let j=0;j<9;j++)dot(x,y+j,mix(snow?sun:pine,ink,j/10+rand()*.28))
    rect(x,y-pick(0,3),1,3,snow?sun:pine)
   }
   for(let i=0;i<270;i++){
    let x=pick(0,127),y=pick(ground(x)+4,130)
    rect(x,y,pick(1,3),1,mix(ink,snow?sun:blue,rand()*.36))
    if(i%6===0&&y>ground(x)+8){rect(x,y-3,1,4,pine);dot(x,y-3,i%2?shine:sun)}
   }
  }
  if(forest||!sea&&k!==5&&k!==3){
   for(let j=0;j<(forest?20:7);j++){
    let x=rand()<.6?pick(-3,21):pick(110,131)
    tree(x,ground(x)+3,pick(18,forest?74:48),ink)
   }
  }
  if(k===8){
   rect(0,94,128,34,ink);rect(0,94,128,2,far);rect(0,113,128,1,pine)
   for(let j=0;j<128;j+=22)rect(j,119,14,2,sun)
  }
  if(k>=0){
   let x=k===5?57:k===3?46:51,y=k===5?106:k===3?79:ground(x)+3
   let accent=rgb(colors[color]||diffusion.defaults[k-8]||(['ffa551','fff0cf','d75550','ec464a','ec4859','ec6651','e75a49','dc4864'][k]))
   const palette=[0,0x231d39,k===3?0x549bc9:mix(accent,0x322044,.54),k<2?accent:0xe8bb8c,0xfff1cf,k<2?0xff8984:accent,0xffdf71]
   if(k===0&&color==="hitam")palette[1]=0xffd25e; if(k===1&&!color)palette[3]=0xffdeb6
   const sprite=k>=8?diffusion.sample(k-8,seed).sprite:decode(k,noise(),noise())
   if(k>=8){
    x=54
    if(k===8)y=116
    if(k===11)y=129
    if([10,12,14,15,17].includes(k))y=73
    palette[1]=0x211932
    palette[2]=mix(accent,0x242143,.53)
    palette[3]=accent
    palette[4]=k===12?accent:0xfff8df
    if(k===13)palette[2]=0x439748; if(k===16)palette[4]=0xffdb54; if(k===8||k===9)palette[4]=0xffea9b
    if(k===11)for(let i=0;i<7;i++)disk(pick(87,100),pick(75,96),pick(1,2),shine)
   }
   const scale=2
   for(let i=0;i<1024;i++)if(sprite[i]){
    let dx=x+((i%32)-16)*scale,dy=y+((i>>5)-30)*scale
    for(let [ox,oy] of [[1,0],[-1,0],[0,1],[0,-1]])rect(dx+ox,dy+oy,scale,scale,ink)
   }
   for(let i=0;i<1024;i++)if(sprite[i])rect(x+((i%32)-16)*scale,y+((i>>5)-30)*scale,scale,scale,palette[sprite[i]])
   if(k===5)for(let i=0;i<24;i++)rect(x+noise()*22,y+pick(1,6),pick(1,7),1,shine)
  }
  if(snow)for(let j=0;j<110;j++)dot(pick(0,127),pick(0,127),sun)
  if(flip)for(let j=0;j<128;j++)pixels.subarray(j*128,(j+1)*128).reverse()
  return {pixels,info}
 }
 return {render,parse}
})()
if(typeof module!=='undefined')module.exports=Pixel
