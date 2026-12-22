let nsfwOn=false,sourceRGB=null,gateId=0
async function enableEditorial(){
 const ticket=++gateId
 if(!sourceRGB){
  const im=new Image()
  im.src='data:image/png;base64,/*ATLAS*/'
  await im.decode()
  if(ticket!==gateId||!panel.open||!$('#accept18')?.checked)return
  const cv=document.createElement('canvas');cv.width=cv.height=1254
  const ctx=cv.getContext('2d');ctx.drawImage(im,0,0)
  const rgba=ctx.getImageData(0,0,1254,1254).data
  sourceRGB=new Uint8Array(1254*1254*3)
  for(let i=0,j=0;i<rgba.length;i+=4){sourceRGB[j++]=rgba[i];sourceRGB[j++]=rgba[i+1];sourceRGB[j++]=rgba[i+2]}
 }
 nsfwOn=true
 $('#privacy').hidden=false
 editorialPanel()
}
function lockEditorial(){
 gateId++;nsfwOn=false;sourceRGB=null
 if(panel.open)panel.close()
 body.replaceChildren()
 $('#privacy').hidden=true
 for(const c of chats)for(let i=c.length-1;i>=0;i--)if(c[i].nsfw)c.splice(i,1)
 render()
}
function portraitCanvas(cv,r,size){
 const img=Editorial.draw(sourceRGB,r,size)
 cv.width=cv.height=size
 const ctx=cv.getContext('2d'),data=ctx.createImageData(size,size)
 img.forEach((v,j)=>{const i=j*4;data.data[i]=v>>16;data.data[i+1]=(v>>8)&255;data.data[i+2]=v&255;data.data[i+3]=255})
 ctx.putImageData(data,0,0)
}
function editorialPanel(preset=0,style='alami',closeup=false,size=512,seed=''){
 if(!nsfwOn){
  show('NSFW · 18+','<p>Potret glamor realistis tokoh fiktif dewasa berpakaian lengkap. Mode ini opsional dan berlaku selama sesi halaman.</p><label><input type="checkbox" id="accept18" style="width:auto"> Saya berusia 18 tahun atau lebih dan ingin membuka kategori ini.</label><p></p><button class="go" id="unlock18" disabled>Aktifkan mode 18+</button> <button id="cancel18">Batal</button><output></output>')
  $('#cancel18').onclick=()=>panel.close()
  $('#accept18').onchange=()=>$('#unlock18').disabled=!$('#accept18').checked
  $('#unlock18').onclick=async()=>{if(!$('#accept18').checked)return;$('#unlock18').disabled=true;try{await enableEditorial()}catch{$('output').textContent='Potret tidak dapat dimuat. Silakan buka ulang halaman.'}}
  return
 }
 show('Editorial · NSFW 18+','<p>Empat potret sintetis dewasa. Atur warna dan bingkai dari potret yang dipilih. Identitas dan pose tetap.</p><div id="looks"></div><div class="settings"><label>Warna<select id="tone"></select></label><label>Bingkai<select id="crop"><option>Normal</option><option>Dekat</option></select></label></div><div class="settings"><label>Ukuran PNG<select id="dimension"><option>256</option><option>512</option><option>1024</option></select></label><label>Seed opsional<input id="edSeed" type="number" min="0" max="4294967295" placeholder="Acak"></label></div><button class="go" id="compose">Buat variasi</button> <button id="lock">Matikan &amp; hapus</button><output></output>')
 const choose=i=>{preset=i;Array.from($('#looks').children).forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)))}
 Editorial.titles.forEach((title,i)=>{
  const b=button($('#looks'),'',()=>choose(i))
  const cv=el(b,'canvas','')
  portraitCanvas(cv,Editorial.recipe(title,42),192)
  el(b,'span',title)
 })
 choose(preset)
 for(const t of Editorial.styles)el($('#tone'),'option',t)
 $('#tone').value=style;$('#crop').selectedIndex=Number(closeup);$('#dimension').value=size;$('#edSeed').value=seed
 $('#compose').onclick=()=>{
  if(!$('#edSeed').checkValidity()){$('output').textContent='Gunakan bilangan bulat dari 0 sampai 4294967295.';return}
  const n=$('#edSeed').value===''?seed32():Number($('#edSeed').value)
  addPortrait(Editorial.titles[preset]+' '+$('#tone').value+' '+$('#crop').value,n,Number($('#dimension').value))
 }
 $('#lock').onclick=lockEditorial
}
function addPortrait(prompt,seed,size){
 if(!nsfwOn)return editorialPanel()
 const r=Editorial.recipe(prompt,seed)
 current.push({nsfw:true,q:'NSFW · 18+ · '+r.title,source:'Editorial · variasi preset',image:{seed,size},recipe:r})
 if(panel.open)panel.close()
 side.classList.remove('open')
 render()
}
function displayPortrait(parent,m){
 if(!nsfwOn)return
 const r=m.recipe,size=m.image.size
 const cv=el(parent,'canvas','','portrait')
 portraitCanvas(cv,r,size)
 el(parent,'small',r.style+' · '+size+' px · seed '+r.seed+' · tidak disertakan dalam ekspor riwayat')
 const row=el(parent,'div','','imageActions')
 button(row,'Unduh PNG',()=>cv.toBlob(blob=>download(blob,'Fadhips-NSFW-'+r.seed+'.png')),'go')
 button(row,'Variasi',()=>addPortrait(r.title+' '+r.style+(r.closeup?' dekat':''),seed32(),size))
 button(row,'Ubah',()=>editorialPanel(r.subject,r.style,r.closeup,size,r.seed))
 button(row,'Matikan & hapus',lockEditorial)
}
$('#privacy').onclick=lockEditorial
panel.addEventListener('close',()=>{if(!panel.open&&($('#looks')||$('#accept18')))body.replaceChildren()})
