// Class-conditioned x0 prediction with a cosine schedule and deterministic DDIM.
const Diffusion=(()=>{
 const checkpoint=require('./model/diffusion.json')
 const aliases=['mobil|car|sedan','robot|bot|android','ufo|piring terbang','ikan|fish','hantu|ghost','apel|apple','hati|love|heart','bintang|star','bunga|flower','planet|saturnus|saturn','cangkir|gelas|kopi|mug','kepiting|crab']
 const defaults=['f35551','51cad3','a382f8','ffa844','c7cffb','f85856','fa5380','ffd345','ff8bcd','ff9349','6dded6','fc6841']
 let layers
 function id(s){
  const text=' '+s.toLowerCase().replace(/[^a-z]+/g,' ')+' '
  return aliases.findIndex(pattern=>new RegExp(' ('+pattern+') ').test(text))
 }
 function denoise(x,label,a){
  if(!layers)layers=checkpoint.weights.map(([scale,str])=>{
   const arr=Uint8Array.from(atob(str),c=>c.charCodeAt(0))
   const view=new DataView(arr.buffer)
   return Float32Array.from({length:arr.length/2},(_,i)=>view.getInt16(i*2,true)*scale)
  })
  let h=new Float32Array(2064)
  h.set(x);h[2048+label]=9
  h.set([Math.sin(a)*4,Math.cos(a)*4,Math.sin(2*a)*4,Math.cos(2*a)*4],2060)
  for(let j=0;j<6;j+=2){
   const w=layers[j],b=layers[j+1],next=new Float32Array(b.length)
   for(let i=0;i<b.length;i++){
    let value=b[i],offset=i*h.length
    for(let r=0;r<h.length;r++)value+=h[r]*w[offset+r]
    next[i]=j===4?Math.max(-1,Math.min(1,value)):value/(1+Math.exp(-value))
   }
   h=next
  }
  return h
 }
 const cache=new Map()
 function sample(k,seed){
  const key=k+'-'+seed
  if(cache.has(key))return cache.get(key)
  let state=seed>>>0
  const u=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return (state+.5)/4294967296}
  let x=Float32Array.from({length:2048},()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u()))
  const snapshots=[],steps=20
  for(let t=steps;t>0;t--){
   if([20,15,10,5].includes(t))snapshots.push(x.slice(0,1024))
   const a=t*Math.PI/(2*steps),b=(t-1)*Math.PI/(2*steps)
   const pred=denoise(x,k,a)
   const ratio=Math.sin(b)/Math.sin(a)
   for(let j=0;j<x.length;j++)x[j]=pred[j]*Math.cos(b)+ratio*(x[j]-Math.cos(a)*pred[j])
  }
  snapshots.push(x.slice(0,1024))
  const sprite=Array.from({length:1024},(_,i)=>x[i]<0?0:Math.min(4,Math.max(1,Math.round(x[i+1024]*1.5+2.5))))
  const record={sprite,snapshots}
  if(cache.size>=48)cache.delete(cache.keys().next().value)
  cache.set(key,record)
  return record
 }
 return {id,sample,defaults,names:checkpoint.names}
})()
if(typeof module!=='undefined')module.exports=Diffusion
