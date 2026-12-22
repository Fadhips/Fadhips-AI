// Generator lokal. Simpan resep di riwayat, buat ulang piksel bila diperlukan.
const artwork=[
 ['Kucing jingga di tepi danau saat senja',12],
 ['Rumah di danau dengan aurora',14],
 ['Perahu di laut saat senja',17],
 ['Roket di kota malam',15],
 ['Kelinci di hutan salju pagi',13],
 ['Jamur di hutan siang',16],
 ['Mercusuar pantai malam',18],
 ['Kastel di gunung salju siang',19]
]
const newArt=['Mobil merah di kota senja','Robot biru di gunung aurora','UFO di hutan malam','Ikan jingga di laut pagi','Hantu putih di hutan malam','Apel merah di danau siang','Hati pink malam','Bintang kuning di kota malam','Bunga di danau pagi','Planet di langit malam','Cangkir di gunung senja','Kepiting di pantai siang'].map((q,i)=>[q,42+i])
function trace(parent,label,seed){
 const d=el(parent,'details','')
 el(d,'summary','Lihat proses diffusion · 20 langkah')
 el(d,'small','Lima cuplikan siluet objek 32 × 32, sebelum diberi warna dan latar.')
 const strip=el(d,'div','','denoise')
 Diffusion.sample(label,seed).snapshots.forEach((v,i)=>{
  let block=el(strip,'div',''),c=el(block,'canvas','')
  c.width=c.height=32
  const ctx=c.getContext('2d'),img=ctx.createImageData(32,32)
  v.forEach((value,j)=>{
   let z=Math.max(0,Math.min(1,(value+1)/2))
   img.data.set([18+180*z,45+200*z,46+111*z,255],j*4)
  })
  ctx.putImageData(img,0,0)
  el(block,'small',String(i*5))
 })
}
const seed32=()=>crypto.getRandomValues(new Uint32Array(1))[0]
function paint(canvas,image,size){
 const raw=document.createElement('canvas')
 raw.width=raw.height=128
 const ctx=raw.getContext('2d'),bitmap=ctx.createImageData(128,128)
 image.pixels.forEach((c,j)=>{
  bitmap.data[4*j]=c>>16;bitmap.data[4*j+1]=(c>>8)&255;bitmap.data[4*j+2]=c&255;bitmap.data[4*j+3]=255
 })
 ctx.putImageData(bitmap,0,0)
 canvas.width=canvas.height=size
 const dest=canvas.getContext('2d')
 dest.imageSmoothingEnabled=false
 dest.drawImage(raw,0,0,size,size)
}
function createPicture(prompt,seed,size){
 const category=Editorial.classify(prompt)
 if(category==='blocked')throw Error('Prompt diblokir oleh filter gambar.')
 if(category==='adult'){
  if(!nsfwOn)throw Error('Aktifkan NSFW 18+ untuk potret editorial.')
  return addPortrait(prompt,seed,size)
 }
 const frame=Pixel.render(prompt,seed)
 const m={q:prompt,source:frame.info.label>=0?'Fadhips Diffusion':'Fadhips Pixel',image:{seed,size},answer:frame.info.object+' · '+frame.info.theme}
 current.push(m)
 if(panel.open)panel.close()
 side.classList.remove('open')
 render()
}
function imageMessage(parent,m){
 if(m.nsfw)return displayPortrait(parent,m)
 const {seed,size}=m.image
 const cv=el(parent,'canvas','','picture');cv.setAttribute('aria-label',m.q)
 const frame=Pixel.render(m.q,seed)
 paint(cv,frame,size)
 el(parent,'small',size+' × '+size+' px  ·  Seed '+seed)
 if(frame.info.label>=0)trace(parent,frame.info.label,seed)
 const row=el(parent,'div','','imageActions')
 button(row,'Unduh PNG',()=>cv.toBlob(blob=>download(blob,'Fadhips-'+seed+'.png')),'go')
 button(row,'Variasi',()=>createPicture(m.q,seed32(),size))
 button(row,'Ubah prompt',()=>openImage(m.q,seed,size))
}
function openImage(prompt='',seed='',size=512){
 show('Buat gambar','<p>Pilih satu objek. Model otomatis mengikuti kata kunci di prompt.</p><div id="artmode"><button id="newArt">Diffusion · 12</button><button id="oldArt">Pixel · 8</button><button id="adultTab">NSFW 18+</button></div><div id="tiles"></div><label>Prompt<textarea id="describe" rows="2" maxlength="360" placeholder="Kucing biru di danau saat malam"></textarea></label><div class="settings"><label>Ukuran PNG<select id="resolution"><option>256</option><option>512</option><option>1024</option><option>128</option></select></label><label>Seed opsional<input type="number" id="seed" placeholder="Acak" min="0" max="4294967295"></label></div><button id="createImage" class="go">Buat gambar</button><output id="warning"></output><details><summary>Kata kunci yang bisa dipakai</summary>Objek utama (pilih satu) — mobil, robot, UFO, ikan, hantu, apel, hati, bintang, bunga, planet, cangkir, kepiting, kucing, kelinci, rumah, roket, jamur, perahu, mercusuar, kastel. Latar — gunung, hutan, kota, danau, laut. Suasana — senja, malam, pagi, siang, aurora, salju. Warna objek — merah, biru, hijau, kuning, ungu, pink, jingga, putih, hitam, cokelat. Kata lain bisa diabaikan. Resolusi asli 128 × 128.</details>')
 $('#describe').value=prompt;$('#seed').value=seed;$('#resolution').value=size
 function tiles(useNew){
 $('#tiles').replaceChildren()
 $('#newArt').className=useNew?'go':''
 $('#oldArt').className=useNew?'':'go'
 for(const [text,num] of useNew?newArt:artwork){
  const tile=button($('#tiles'),'',()=>{$('#describe').value=text;$('#seed').value=num})
  tile.title=text;tile.setAttribute('aria-label',text)
  paint(el(tile,'canvas',''),Pixel.render(text,num),128)
 }
 }
 $('#adultTab').onclick=()=>editorialPanel()
 if(Editorial.classify(prompt)!=='general')$('#warning').textContent='Filter aktif. Potret dewasa tersedia di kategori NSFW 18+. Prompt eksplisit dan horor diblokir.'
 $('#newArt').onclick=()=>tiles(true)
 $('#oldArt').onclick=()=>tiles(false)
 tiles(!prompt||Diffusion.id(prompt)>=0)
 $('#createImage').onclick=()=>{
  let raw=$('#seed').value,n=raw===''?seed32():Number(raw)
  if(!$('#seed').checkValidity()||!Number.isInteger(n)||n<0||n>4294967295){$('#warning').textContent='Gunakan seed bulat dari 0 sampai 4294967295.';return}
  try{createPicture($('#describe').value.trim(),n,Number($('#resolution').value))}
  catch(e){$('#warning').textContent=e.message}
 }
}
$('#image').onclick=()=>openImage()
