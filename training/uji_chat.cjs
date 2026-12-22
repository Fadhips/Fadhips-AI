// Uji fitur terarah. Argumen opsional menunjuk engine.js versi lain.
const {answer,clean}=require(require('path').resolve(process.argv[2]||__dirname+'/../engine.js'))
const fs=require('fs')
const cases=[
 [['kak tolong jelasin github sebentar'],/layanan.*Git/i],
 [['tolong jelaskan apa itu API key'],/kunci.*layanan/i],
 [['apa artinya penguapan'],/cairan.*gas/i],
 [['apa itu planet'],/mengorbit/i],
 [['apa sih fungsi DNS'],/domain/i],
 [['beda RAM dan SSD'],/RAM.*SSD/is],
 [['apa perbedaan Git dan GitHub'],/Git .*GitHub/is],
 [['CPU vs GPU'],/CPU.*GPU/is],
 [['Kecerdasan buatan itu apa ya'],/AI adalah/i],
 [['aku mau belajar python dari nol'],/input\(/],
 [['apa itu git hub','kasih contohnya dong'],/Issues/],
 [['jelaskan gravitasi','misalnya apa'],/bola/i],
 [['apa itu cpu','kalau gpu','contohnya'],/Intel UHD/],
 [['apa itu ram','bedanya sama ssd'],/RAM.*SSD/is],
 [['hobiku main gitar','apa hobiku'],/main gitar/i],
 [['aku tinggal di Bandung','aku tinggal di Malang','aku tinggal di mana'],/malang/i],
 [['warna favoritku biru','apa warna favoritku'],/biru/i],
 [['aku bosan','keyboard'],/benar/i],
 [['aku lagi sedih banget'],/bercerita/i],
 [['tolong hitung 12,5% dari 80'],/= 10\./],
 [['3 jam berapa menit'],/180 menit/],
 [['1,5 km ke m'],/1500 m/],
 [['median dari 1 3 5 9'],/Hasilnya 4\./],
 [['berapa rata-rata 4, 5, 9'],/Hasilnya 6\./],
 [['apa itu fotosintesis','contohnya dong'],/tanaman/i]
]
let failures=0
for (const [dialog,re] of cases){
 const history=[]
 for (const q of dialog){
   const [text,source,topic]=answer(clean(q),history,'auto')
   history.unshift({q,answer:text,source,topic})
 }
 if(!re.test(history[0].answer)){
   console.log('Gagal',dialog,history[0].answer.slice(0,75))
   failures++
 }
}
console.log('Uji fitur',cases.length-failures,'/',cases.length)
const db=require('../model/db.json')
for(const file of ['uji','uji_bebas','uji_baru']){
 const rows=fs.readFileSync(__dirname+'/'+file+'.txt','utf8').trim().split('\n')
 let count=0
 for(const line of rows){
   const [q,k]=line.split('|')
   const expected=file==='uji'?k:db['apa itu '+k]
   if(answer(clean(q),[],'auto')[0]===expected)count++
   else {console.log('Tidak cocok',q);failures++}
 }
 console.log(file,count,'/',rows.length)
}
if(failures)process.exitCode=1
