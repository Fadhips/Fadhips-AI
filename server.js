'use strict'
const web = require('./web')
const terminal=require('./terminal')
const http = require('node:http')
const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const crypto = require('node:crypto')

const dir = path.resolve(process.env.FADHIPS_HOME || path.join(os.homedir(), '.config', 'fadhips-ai'))
const port = Number(process.env.FADHIPS_PORT || 8787)
const host = '127.0.0.1'
const route = '/v1/chat/completions'
const Editorial=require('./editorial')
const atlas=require('./atlas')
const adultEnabled=process.env.FADHIPS_ADULT==='1'
const Pixel = require('./pixel')
const png = require('./png')
const imageRoute = '/v1/images/generations'
const models = ['fadhips', 'fadhips-raw', 'fadhips-code','fadhips-medium']
const file = path.join(dir,'api.key')
const freshKey = () => 'fdh_' + crypto.randomBytes(32).toString('base64url')

function readKey(){
  const stat=fs.lstatSync(file)
  if(!stat.isFile() || (process.platform!=='win32' && (stat.mode & 0o077)))
    throw Error('Periksa api.key. Di Linux gunakan chmod 600 pada file kunci.')
  const key=fs.readFileSync(file,'utf8').trim()
  if(!/^fdh_[a-zA-Z0-9_-]{43}$/.test(key))throw Error('Kunci rusak. Gunakan node server.js rotate.')
  return key
}

function setup(rotate=false){
  fs.mkdirSync(dir,{recursive:true,mode:0o700})
  if(rotate){
    const tmp=file+'.'+crypto.randomUUID()
    fs.writeFileSync(tmp,freshKey()+'\n',{flag:'wx',mode:0o600})
    fs.renameSync(tmp,file)
  } else if(!fs.existsSync(file)){
    fs.writeFileSync(file,freshKey()+'\n',{flag:'wx',mode:0o600})
  }
  return readKey()
}

function auth(header){
  if(typeof header!=='string'||!/^Bearer fdh_[a-zA-Z0-9_-]{43}$/i.test(header))return false
  return crypto.timingSafeEqual(Buffer.from(header.slice(7)),Buffer.from(readKey()))
}

function send(res,status,value){
  if(status===401) res.setHeader('WWW-Authenticate','Bearer')
  res.writeHead(status,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'})
  res.end(JSON.stringify(value))
}
function fail(res,status,message){
  send(res,status,{error:{message,type:status===401?'authentication_error':status>=500?'server_error':'invalid_request_error',code:status}})
}
let longActive=false
function inferLong(q,res,push){
  const {Worker}=require('node:worker_threads')
  return new Promise((resolve,reject)=>{
    const worker=new Worker(path.join(__dirname,'raw-worker.js'),{workerData:{q,stream:!!push}})
    longActive=true
    const close=()=>worker.terminate()
    res.once('close',close)
    worker.on('message',({text,result})=>{if(result)resolve(result);else if(push&&!res.destroyed)push(text)})
    worker.once('error',reject)
    worker.once('exit',()=>{
      longActive=false
      res.off('close',close)
      reject(Error('Worker berhenti'))
    })
  })
}
async function complete(data,res){
  const {clean, answer, subjects, encode} = require('./engine')
  if(!data||typeof data!=='object'||Array.isArray(data))return fail(res,400,'Kirim objek JSON.')
  const {model,messages}=data
  if(!models.includes(model))return fail(res,400,'Gunakan model fadhips, fadhips-code, fadhips-medium atau fadhips-raw.')
  if(Object.keys(data).some(k=>!['model','messages','stream','web'].includes(k)) ||
      (data.web!==undefined && typeof data.web!=='boolean') || (data.stream!==undefined && typeof data.stream!=='boolean'))
    return fail(res,400,'Hanya model, messages, serta web dan stream berupa boolean yang didukung.')
  if(Array.isArray(messages)&&messages.some(m=>typeof m?.content==='string'&&m.content.length>32768))
    return fail(res,413,'Batas panjang pesan 32.768 karakter.')
  if(!Array.isArray(messages)||messages.length<1||messages.length>101||messages.at(-1)?.role!=='user'||
      messages.some(m=>!m||!['user','assistant'].includes(m.role)||typeof m.content!=='string'||
        !clean(m.content)))
    return fail(res,400,'Kirim 1–101 pesan teks user/assistant hingga 32.768 karakter per pesan. Pesan terakhir harus user.')
  const medium=model==='fadhips-medium'
  let result
  if(medium){
    try{result=await require('./medium')(messages)}
    catch(e){return fail(res,e.status||503,e.message)}
  }
  const history=[]
  for(const m of medium?[]:messages.slice(0,-1)){
    if(m.role==='user'){
      const q=clean(m.content)
      const topic=subjects(q).at(-1)
      history.unshift({q,topic,original:m.content})
    } else if(history.length) history[0].answer=m.content
  }
  const q=clean(messages.at(-1).content)
  const tokens=medium?0:encode(q).length
  if(tokens>4093)return fail(res,400,'Batas masukan 4.093 token. Sisakan ruang untuk jawaban.')
  const code=model==='fadhips-code'
  const raw=model==='fadhips-raw'
  const long=raw&&tokens>128
  if(long&&longActive)return fail(res,429,'Tunggu inferensi teks panjang sebelumnya selesai.')
  const command=messages.at(-1).content.trim().match(/^\/cari(?:\s+|$)([\s\S]*)/i)
  const context=history.filter(h=>h.answer||!['ulangi','ulangi jawaban tadi','jelaskan lagi'].includes(q)).slice(0,50)
  let local=medium?[result,'Fadhips Medium · Ollama lokal']:!raw?answer(q,context,code?'code':'auto',undefined,messages.at(-1).content):null
  if(data.web===false&&local?.[1]==='Konteks web')local=[local[3].startsWith('kalender ')?local[0]:'Pencarian dinonaktifkan untuk permintaan ini.','Lokal saja']
  if(local?.[1]==='Terminal · siap')local=await terminal.execute(local[2])
  const automatic=!medium&&!raw&&data.web!==false&&!command?web.automatic(messages.at(-1).content,local):null
  if(!medium&&!raw&&!code&&data.web!==false&&(command||automatic)){
    const searchQuery=command?command[1]:automatic
    const calendar=local?.[1]==='Konteks web'&&searchQuery.startsWith('kalender ')
    const sources=await lookup(searchQuery,res,calendar?local[0]:'')
    if(!sources)return
    if(calendar)sources.answer=local[0]+' (Kalender lokal)'
    const content=[calendar?sources.answer:sources.summary,sources.note,...sources.sources.map((s,i)=>'['+(i+1)+'] '+s.title+'\n'+s.url)].filter(Boolean).join('\n\n')
    const meta={id:'chatcmpl-'+crypto.randomUUID(),created:Math.floor(Date.now()/1000),model,fadhips_source:'Internet',search_query:searchQuery,...sources}
    if(data.stream){
      res.writeHead(200,{'Content-Type':'text/event-stream; charset=utf-8','Cache-Control':'no-store'})
      const chunk={...meta,object:'chat.completion.chunk',choices:[{index:0,delta:{role:'assistant',content},finish_reason:null}]}
      res.write('data: '+JSON.stringify(chunk)+'\n\n')
      chunk.choices=[{index:0,delta:{},finish_reason:'stop'}]
      return res.end('data: '+JSON.stringify(chunk)+'\n\ndata: [DONE]\n\n')
    }
    return send(res,200,{...meta,object:'chat.completion',choices:[{index:0,message:{role:'assistant',content},finish_reason:'stop'}]})
  }
  const meta={id:'chatcmpl-'+crypto.randomUUID(),created:Math.floor(Date.now()/1000),model}
  if(data.stream){
    res.writeHead(200,{'Content-Type':'text/event-stream; charset=utf-8','Cache-Control':'no-store','X-Accel-Buffering':'no'})
    function chunk(delta,finish_reason=null,source){
      const payload={...meta,object:'chat.completion.chunk',choices:[{index:0,delta,finish_reason}],fadhips_source:source}
      res.write('data: '+JSON.stringify(payload)+'\n\n')
    }
    chunk({role:'assistant'})
    let emitted=false
    function push(text){emitted=true;chunk({content:text})}
    const [text,source]=local||(long?await inferLong(q,res,push):answer(q,context,'raw',push))
    if(!emitted)for(const part of text.match(/\S+\s*|\s+/gu)||[])push(part)
    chunk({},'stop',source)
    return res.end('data: [DONE]\n\n')
  }
  const [content,source]=local||(long?await inferLong(q,res):answer(q,context,'raw'))
  send(res,200,{...meta,object:'chat.completion',
    choices:[{index:0,message:{role:'assistant',content},finish_reason:'stop'}],fadhips_source:source})
}
let activeSearches=0
async function lookup(input,res,prefix=''){
  let query
  try{query=web.query(input)}catch(e){fail(res,400,e.message);return}
  if(activeSearches>=3){fail(res,429,'Tunggu pencarian sebelumnya selesai.');return}
  activeSearches++
  try{return await web.search(query,true)}
  catch(e){fail(res,502,(prefix?prefix+' ':'')+e.message)}
  finally{activeSearches--}
}
async function handle(req,res){
  const address=host+':'+req.socket.localPort
  const local=req.headers.host===address
  if(local&&req.method==='GET'&&req.url==='/'){
    const page=fs.readFileSync(path.join(__dirname,'demo/Fadhips.html'),'utf8').replaceAll('· 3.0','· 3.2').replaceAll('Fadhips AI 3.0','Fadhips AI 3.2')
      .replace('messages:[{role:\'user\',content:q}]',`messages:mediumMessages(history[0],q)`)
      .replace('const localWeb=',`function mediumMessages(prev,q){
        const current={role:'user',content:q}
        if(prev?.mode!=='medium'||!prev.answer||!prev.source?.includes('Ollama lokal')||prev.q.length>512||prev.answer.length>1024)return [current]
        return [{role:'user',content:prev.q},{role:'assistant',content:prev.answer},current]
      }
      const localWeb=`)
      .replace('Hanya pesan ini dikirim ke Ollama lokal.', 'Permintaan contoh dapat memakai satu giliran Medium sebelumnya di perangkat.')
    res.writeHead(200,{'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store','X-Frame-Options':'DENY','Referrer-Policy':'no-referrer'})
    if(process.env.FADHIPS_MEDIUM==='1')return res.end(page.replace('data-local="no"','data-local="yes"').replace('data-medium="no"','data-medium="yes"'))
    return res.end(page.replace('data-local="no"','data-local="yes"'))
  }
  const browser=local&&['/v1/search','/v1/terminal','/v1/medium'].includes(req.url)&&req.headers.origin==='http://'+address&&req.headers['x-fadhips']===req.url.slice(4)
  if(!browser&&!auth(req.headers.authorization))return fail(res,401,'API key tidak ada atau tidak valid.')
  if(req.url==='/v1/models' && req.method==='GET')
    return send(res,200,{object:'list',data:[...models,"fadhips-pixel","fadhips-diffusion",...(adultEnabled?["fadhips-editorial"]:[])].map(id=>({id,object:'model',created:0,owned_by:'fadhips'}))})
  if(req.url!=='/v1/medium'&&req.url!==route&&req.url!==imageRoute&&req.url!=='/v1/search'&&req.url!=='/v1/terminal')return fail(res,404,'Endpoint tidak ditemukan.')
  if(req.method!=='POST')return fail(res,405,'Gunakan POST.')
  if(req.headers['content-type']?.split(';')[0].trim().toLowerCase()!=='application/json')
    return fail(res,415,'Gunakan Content-Type application/json.')
  let size=0, parts=[]
  for await(const c of req){
    size+=c.length
    if(size>(req.url===route||req.url==="/v1/medium"?131072:32768))return fail(res,413,'Ukuran permintaan terlalu besar.')
    parts.push(c)
  }
  let data
  try{ data=JSON.parse(Buffer.concat(parts).toString('utf8')) }
  catch{return fail(res,400,'JSON tidak valid.')}
  if(req.url==='/v1/medium')return complete({messages:data?.messages,model:'fadhips-medium',web:false},res)
  if(req.url==='/v1/terminal'){
    if(typeof data?.query!=='string'||data.query.length>360)return fail(res,400,'Pertanyaan terminal tidak valid.')
    const plan=answer(clean(data.query),[],'auto')
    if(plan[1]!=='Terminal · siap')return fail(res,400,'Aksi tidak tersedia.')
    return send(res,200,await terminal.execute(plan[2]))
  }
  if(req.url==='/v1/search'){
    const hits=await lookup(data?.query,res)
    if(hits)send(res,200,hits)
    return
  }
  if(req.url===imageRoute){
    if(!data || typeof data.prompt!=='string' || !data.prompt.trim() || data.prompt.length>360 ||
       (data.model!==undefined&&!['fadhips-pixel','fadhips-diffusion','fadhips-editorial'].includes(data.model)) ||
       (data.n!==undefined&&data.n!==1) ||
       (data.response_format!==undefined&&data.response_format!=='b64_json') ||
       Object.keys(data).some(k=>!['model','prompt','size','seed','n','response_format','adult'].includes(k)))
      return fail(res,400,'Gunakan fadhips-pixel atau fadhips-diffusion, satu prompt (maksimal 360 karakter), n=1, dan format b64_json.')
    const size=data.size===undefined?'512x512':data.size
    const seed=data.seed===undefined?crypto.randomBytes(4).readUInt32LE(0):data.seed
    if(!['128x128','256x256','512x512','1024x1024'].includes(size)||!Number.isInteger(seed)||seed<0||seed>4294967295)
      return fail(res,400,'Ukuran persegi 128, 256, 512 atau 1024. Seed berupa bilangan bulat 0–4294967295.')
    const category=Editorial.classify(data.prompt)
    if(category==='blocked')return fail(res,403,'Kategori gambar ini diblokir.')
    if(category==='adult'||data.model==='fadhips-editorial'){
      if(!adultEnabled||data.adult!==true||data.model!=='fadhips-editorial')
        return fail(res,403,'NSFW 18+ perlu mode server aktif, model editorial dan konfirmasi adult.')
      let details
      try{details=Editorial.recipe(data.prompt,seed)}catch(e){return fail(res,403,e.message)}
      const n=parseInt(size,10)
      const pixels=Editorial.draw(atlas(),details,n)
      return send(res,200,{created:Math.floor(Date.now()/1000),model:data.model,seed,size,nsfw:true,
        data:[{b64_json:png(pixels,n).toString('base64')}],details})
    }
    let frame
    try{frame=Pixel.render(data.prompt,seed)}catch(e){return fail(res,400,e.message)}
    if(data.model && data.model!==frame.info.engine)
      return fail(res,400,'Objek ini memakai '+frame.info.engine+'. Hilangkan model untuk pemilihan otomatis.')
    return send(res,200,{created:Math.floor(Date.now()/1000),model:frame.info.engine,nsfw:false,seed,size,
      data:[{b64_json:png(frame.pixels,parseInt(size,10)).toString('base64')}],details:frame.info})
  }
  await complete(data,res)
}
function main(){
  const cmd=process.argv[2]||'start'
  if(!['start','key','rotate'].includes(cmd))throw Error('Gunakan start, key, atau rotate.')
  if(!Number.isInteger(port)||port<0||port>65535)throw Error('Port harus 0 sampai 65535.')
  const first=!fs.existsSync(file)
  const key=setup(cmd==='rotate')
  if(cmd!=='start'){console.log(key);return}
  // CLI key operations never need model weights. Warm the server before listening.
  require('./engine')
  const server=http.createServer({requestTimeout:15000,headersTimeout:10000},(req,res)=>{
    handle(req,res).catch(()=>{if(res.headersSent)res.end();else fail(res,500,'Gagal memproses permintaan. Periksa konfigurasi server.')})
  })
  server.keepAliveTimeout=15000
  server.on('error',e=>{console.error('Server tidak dapat dimulai',e.code,'Coba FADHIPS_PORT=8788 node server.js');process.exitCode=1})
  server.listen(port,host,()=>{
    const base='http://'+host+':'+server.address().port
    console.log('Fadhips AI aktif\nBase URL  '+base+'/v1\nEndpoint  '+base+route+'\nGambar    '+base+imageRoute)
    console.log('Chat + pencarian web  '+base+'/')
    if(process.env.FADHIPS_BROWSER==='1'){
      const open=require('node:child_process').spawn('xdg-open',[base+'/'],{stdio:'ignore',detached:true})
      open.on('error',()=>console.log('Buka '+base+'/ di browser.'))
      open.unref()
    }
    if(first && process.stdout.isTTY) console.log('Kunci baru (rahasia)  '+key)
    console.log('Lokasi kunci  '+file+'\nLihat kunci dengan node server.js key di terminal kedua. Ctrl+C untuk berhenti.')
  })
}
try{main()}catch(e){console.error(e.message);process.exitCode=1}
