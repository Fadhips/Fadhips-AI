'use strict'
const {execFile}=require('node:child_process')
const {promisify}=require('node:util')
const run=promisify(execFile)
const image='cr.hf.co/harness-hub/uth-base@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217'
let active=false
const programs={
 halo:'print("Hello world")',
 faktorial:'import math, sys\nprint(math.factorial(int(sys.argv[1])))',
 prima:'import sys, math\nn = int(sys.argv[1])\nprint("prima" if n > 1 and all(n % d for d in range(2, math.isqrt(n)+1)) else "bukan prima")',
 fibonacci:'import sys\na, b = 0, 1\nfor _ in range(int(sys.argv[1])):\n    print(a, end=" ")\n    a, b = b, a+b',
 urut:'import sys\nprint(sorted(map(int, sys.argv[1:])))',
 statistik:'import sys, statistics\nx = list(map(int, sys.argv[1:]))\nprint("Rata-rata:", statistics.mean(x), "Median:", statistics.median(x), "Min:", min(x), "Maks:", max(x))'
}
const info={versi:['python3','--version'],folder:['pwd'],daftar:['ls','-la']}
// No shell, host directories, Docker socket, user scripts or model text inside argv.
const worker='import sys, subprocess, pathlib\np = pathlib.Path(sys.argv[1])\np.write_text(sys.argv[2])\nsubprocess.run(["python3", str(p), *sys.argv[3:]], check=True, timeout=4)'
async function execute(plan){
 const [id,values,origin]=plan
 const problem=msg=>[msg,'Terminal · tidak dijalankan']
 if(process.env.FADHIPS_TERMINAL==='0')return problem('Terminal dinonaktifkan pada server.')
 if(active)return problem('Terminal masih bekerja. Coba lagi setelah selesai.')
 if(!Object.hasOwn(info,id)&&!Object.hasOwn(programs,id))return problem('Aksi tidak dikenal.')
 if(!Array.isArray(values)||values.length>40||!values.every(n=>Number.isSafeInteger(n)&&Math.abs(n)<=9999999))return problem('Angka di luar batas.')
 const code=programs[id]
 const file=id+'.py'
 const args=values.map(String)
 const command=code?['python3',file,...args]:info[id]
 const invocation=code?['python3','-I','-c',worker,file,code,...args]:command
 active=true
 try{
   const {stdout}=await run('docker',['run','--rm','--pull','never','--network','none','--cap-drop','ALL','--security-opt','no-new-privileges','--read-only','--user','65534:65534','--tmpfs','/work:rw,nosuid,nodev,noexec,size=8m,mode=1777','-w','/work','--memory','128m','--pids-limit','32','--cpus','1',image,...invocation],{timeout:25000,maxBuffer:16384})
   return [['$ '+command.join(' '),stdout.trim(),code?'Isi '+file+'\n'+code:'','Selesai dengan kode 0 di Docker sementara.'].filter(Boolean).join('\n\n'),'Terminal · '+origin]
 }catch(e){
   return problem(e.killed?'Waktu eksekusi habis.':e.code==='ENOENT'?'Docker belum terpasang.':'Eksekusi gagal. Pastikan Docker aktif dan jalankan bash Mulai.sh --terminal untuk menyiapkan image.')
 }finally{active=false}
}
module.exports={execute,image}
