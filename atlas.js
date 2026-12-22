// Pembaca khusus untuk atlas PNG RGB8 bawaan. Tidak menerima unggahan.
const fs=require('node:fs'),path=require('node:path'),z=require('node:zlib')
let rgb
module.exports=function atlas(){
 if(rgb)return rgb
 const png=fs.readFileSync(path.join(__dirname,'assets/editorial.png')),parts=[]
 if(png.readUInt32BE(16)!==1254||png.readUInt32BE(20)!==1254||png[24]!==8||png[25]!==2||png[28])throw Error('Atlas tidak sesuai.')
 for(let j=8;j<png.length;){
  let n=png.readUInt32BE(j)
  if(png.toString('ascii',j+4,j+8)==='IDAT')parts.push(png.subarray(j+8,j+8+n))
  j+=12+n
 }
 const stride=3762,source=z.inflateSync(Buffer.concat(parts)),out=Buffer.alloc(1254*stride)
 let p=0,i=0
 for(let y=0;y<1254;y++){
  let type=source[p++]
  for(let x=0;x<stride;x++,i++){
   const a=x>=3?out[i-3]:0,b=y?out[i-stride]:0,c=y&&x>=3?out[i-stride-3]:0
   const da=Math.abs(b-c),db=Math.abs(a-c),dc=Math.abs(a+b-2*c)
   const paeth=da<=db&&da<=dc?a:db<=dc?b:c
   out[i]=source[p++]+(type===0?0:type===1?a:type===2?b:type===3?(a+b)>>1:paeth)
  }
 }
 rgb=out
 return rgb
}
