'use strict'
const http = require('node:http')
const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const crypto = require('node:crypto')
const {clean, answer, topics} = require('./engine')

const dir = path.resolve(process.env.FADHIPS_HOME || path.join(os.homedir(), '.config', 'fadhips-ai'))
const port = Number(process.env.FADHIPS_PORT || 8787)
const host = '127.0.0.1'
const route = '/v1/chat/completions'
const models = ['fadhips', 'fadhips-raw']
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
function complete(data,res){
  if(!data||typeof data!=='object'||Array.isArray(data))return fail(res,400,'Kirim objek JSON.')
  const {model,messages}=data
  if(!models.includes(model))return fail(res,400,'Gunakan model fadhips atau fadhips-raw.')
  if(Object.keys(data).some(k=>!['model','messages','stream'].includes(k)) ||
      (data.stream!==undefined && data.stream!==false))
    return fail(res,400,'Hanya model, messages, dan stream=false yang didukung.')
  if(!Array.isArray(messages)||messages.length<1||messages.length>25||messages.at(-1)?.role!=='user'||
      messages.some(m=>!m||!['user','assistant'].includes(m.role)||typeof m.content!=='string'||
        !clean(m.content)||m.content.length>360))
    return fail(res,400,'Kirim 1–25 pesan teks user/assistant hingga 360 karakter per pesan. Pesan terakhir harus user.')
  const history=[]
  for(const m of messages.slice(0,-1)){
    if(m.role==='user'){
      const q=clean(m.content)
      const topic=topics.find(t=>q===t||q.endsWith(' '+t))
      history.unshift({q,topic})
    } else if(history.length) history[0].answer=m.content
  }
  const q=clean(messages.at(-1).content)
  const [content,source]=answer(q,history.filter(h=>h.answer||!q.startsWith('ulangi')&&q!=='jelaskan lagi').slice(0,12),model==='fadhips'?'auto':'raw')
  send(res,200,{id:'chatcmpl-'+crypto.randomUUID(),object:'chat.completion',
    created:Math.floor(Date.now()/1000),model,
    choices:[{index:0,message:{role:'assistant',content},finish_reason:'stop'}],fadhips_source:source})
}
async function handle(req,res){
  if(!auth(req.headers.authorization))return fail(res,401,'API key tidak ada atau tidak valid.')
  if(req.url==='/v1/models' && req.method==='GET')
    return send(res,200,{object:'list',data:models.map(id=>({id,object:'model',created:0,owned_by:'fadhips'}))})
  if(req.url!==route)return fail(res,404,'Endpoint tidak ditemukan.')
  if(req.method!=='POST')return fail(res,405,'Gunakan POST.')
  if(req.headers['content-type']?.split(';')[0].trim().toLowerCase()!=='application/json')
    return fail(res,415,'Gunakan Content-Type application/json.')
  let size=0, parts=[]
  for await(const c of req){
    size+=c.length
    if(size>32768)return fail(res,413,'Batas permintaan 32 KiB.')
    parts.push(c)
  }
  let data
  try{ data=JSON.parse(Buffer.concat(parts).toString('utf8')) }
  catch{return fail(res,400,'JSON tidak valid.')}
  complete(data,res)
}
function main(){
  const cmd=process.argv[2]||'start'
  if(!['start','key','rotate'].includes(cmd))throw Error('Gunakan start, key, atau rotate.')
  if(!Number.isInteger(port)||port<0||port>65535)throw Error('Port harus 0 sampai 65535.')
  const first=!fs.existsSync(file)
  const key=setup(cmd==='rotate')
  if(cmd!=='start'){console.log(key);return}
  const server=http.createServer({requestTimeout:15000,headersTimeout:10000},(req,res)=>{
    handle(req,res).catch(()=>{if(!res.headersSent)fail(res,500,'Gagal memproses permintaan. Periksa konfigurasi server.')})
  })
  server.on('error',e=>{console.error('Server tidak dapat dimulai',e.code,'Coba FADHIPS_PORT=8788 node server.js');process.exitCode=1})
  server.listen(port,host,()=>{
    const base='http://'+host+':'+server.address().port
    console.log('Fadhips AI aktif\nBase URL  '+base+'/v1\nEndpoint  '+base+route)
    if(first && process.stdout.isTTY) console.log('Kunci baru (rahasia)  '+key)
    console.log('Lokasi kunci  '+file+'\nLihat kunci dengan node server.js key di terminal kedua. Ctrl+C untuk berhenti.')
  })
}
try{main()}catch(e){console.error(e.message);process.exitCode=1}
