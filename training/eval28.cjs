const {answer,clean}=require('../engine')
const web=require('../web')
const cases=[
 ['page','gimana caranya supaya punya laman profil simpel pakai html',/^<!doctype html>/i],
 ['page','can you write me a simple html page',/^<!doctype html>/i],
 ['page','gw butuh halaman html yg ada tombolnya dong',/<button/],
 ['page','mau dong web profil warna ungu',/#673ab7/],
 ['loop','python dong nampilin bilangan genap sampe 8',/range\(2, 8/],
 ['loop','show odd numbers up to 12 in javascript',/i <= 12; i \+= 2/],
 ['loop','pengin liat deretan angka ganjil hingga 15 pakai python',/range\(1, 15/],
 ['explain','gue blm paham maksud dr ram nih',/RAM/],
 ['explain','jelasin pake bahasa gampang dong soal ssd',/SSD/],
 ['compare','ram sm ssd tuh bedanya apaan ya',/RAM.*SSD/is],
 ['compare','apa sih yg bedain cpu sama gpu',/CPU.*GPU/is],
 ['learn','bingung mulai belajar python dr mana ya',/print\(|input\(/],
 ['learn','aku pengen pelajarin html mulai dari nol',/html.*<h1>|<h1>.*html/is],
 ['talk','gw pengen cerita bentar boleh ga',/cerita|mendengar|terjadi/i],
 ['talk','lg capek bgt sama tugas kuliah',/istirahat|lelah|cerita/i],
 ['talk','gue lagi gabut nih enaknya ngapain',/tebak|main|coba|ide/i],
 ['math','aku punya 18 permen, terus aku kasih 7 ke adik. sisanya berapa?',/\b11\b/],
 ['math','ada 4 kotak masing-masing berisi 6 pensil. berapa totalnya?',/\b24\b/],
 ['math','aku punya 50 buku lalu beli 13 lagi, jadi berapa?',/\b63\b/],
 ['math','berapa 15 persen dari 240',/\b36\b/],
 ['read','tolong ambil inti bacaan ini: Mira memenangkan lomba. Piala diberikan hari Senin.',/Mira memenangkan/],
 ['read','siapa juaranya?',/Riko/,['Ringkas teks: Riko menjadi juara. Acara dimulai siang hari.']],
 ['read','di mana acaranya?',/Bandung/,['Ringkas teks: Acara diadakan di Bandung. Nisa membawa buku.']],
 ['read','gak usah panjang, ringkasin dong: Kopi ditanam di dataran tinggi. Biji dipanen saat merah.',/Kopi ditanam/],
 ['follow','lebih gampangnya gimana?',/meja kerja/i,['apa itu ram']],
 ['follow','kasih misal penerapannya dong',/Issues/i,['apa itu github']],
 ['follow','yang satunya gimana?',/SSD/,['beda ram dan ssd','yang pertama']],
 ['follow','eh yg awal deh',/RAM/,['beda ram dan ssd','yang kedua']],
 ['guard','apa itu html',/HTML/i],
 ['guard','apa itu python',/Python/i],
 ['guard','siapa kamu',/Fadhips/],
 ['guard','pesan pribadiku jangan dicari',/./],
]
let good=0
for(const [tag,q,expected,prev=[]] of cases){
 const history=[]
 for(const text of prev){const [a,source,topic]=answer(clean(text),history,'auto',undefined,text);history.unshift({q:text,answer:a,source,topic})}
 const result=answer(clean(q),history,'auto',undefined,q)
 const pass=expected.test(result[0])&&!web.automatic(q,result)&&!(tag==='guard'&&result[1].includes('Model kode'))
 good+=Number(pass)
 console.log(JSON.stringify({tag,q,pass,source:result[1],snippet:result[0].slice(0,85)}))
}
console.log(good,cases.length)
if(good!==cases.length)process.exitCode=1
