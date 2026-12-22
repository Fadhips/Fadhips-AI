const {deflateSync}=require('node:zlib')
function chunk(tag,bytes){
 const buf=Buffer.alloc(12+bytes.length)
 buf.writeUInt32BE(bytes.length)
 buf.write(tag,4)
 bytes.copy(buf,8)
 let crc=-1
 for(let b of buf.subarray(4,-4)){
  crc^=b
  for(let i=0;i<8;i++)crc=(crc>>>1)^((crc&1)?0xedb88320:0)
 }
 buf.writeUInt32BE((~crc)>>>0,buf.length-4)
 return buf
}
module.exports=function png(pixels,size){
 const side=Math.sqrt(pixels.length)
 const header=Buffer.alloc(13)
 header.writeUInt32BE(size);header.writeUInt32BE(size,4)
 header[8]=8;header[9]=2
 const stride=size*3+1,data=Buffer.alloc(stride*size)
 for(let y=0;y<size;y++)for(let x=0;x<size;x++){
  const col=pixels[Math.floor(y*side/size)*side+Math.floor(x*side/size)]
  const i=y*stride+1+x*3
  data[i]=col>>16;data[i+1]=col>>8;data[i+2]=col
 }
 return Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),chunk('IHDR',header),chunk('IDAT',deflateSync(data)),chunk('IEND',Buffer.alloc(0))])
}
