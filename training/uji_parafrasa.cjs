const assert=require('node:assert/strict')
const {clean,answer}=require(process.argv[2]||'../engine')
const cases=[
 [/144 topik/, 'bsa apa aj sih km?', 'Coba ceritain kemampuan kamu dong','Lo tuh jago ngapain aja?', 'apa yg bs km bantuin buat aku', 'km bisa bantu apa aja nih'],
 [/Fadhips/i,'kenalin diri km dong','boleh tau siapa namamu','ini aku ngobrol sama siapa ya','siapa sih elo sebenernya'],
 [/dikembangkan|pengembang|pembuat/i,'siapa yg nyiptain lo','kamu dikembangin sama siapa','pembuat fadhips siapa sih'],
 [/Sama-sama/i,'makasiii ya kak','thx udah nolongin aku','thanks bgt yaa'],
 [/kabar|siap|baik/i,'gmn kbr km hari ini','apa kabarmu sekarang nih'],
 [/sampai|jumpa/i,'dah dulu yaa','aku pamit dulu deh'],
 [/komputer|matematika|programmer/i,'bikin gw ngakak dong','hibur aku pake jokes','ada yg lucu ga'],
 [/gigi|tebak/i,'yuk maen tebak tebakan','kasih gue teka teki dong'],
 [/GitHub.*layanan/i,'jelasin dong githbu itu apaan','apa tuh github sebenernya'],
 [/CPU.*GPU|GPU.*CPU/is,'apa yg membedakan CPU dgn GPU','cpu sm gpu bedany apaan','tolong bandingin gpu dan cpu'],
 [/RAM.*SSD|SSD.*RAM/is,'ram sama ssd apa bedanya ya','bedain dong ssd ama ram'],
 [/def tambah/,'contohin fungsi di piton dong','kasih contoh fungsi python dong'],
 [/prosesor/i,'mksd dari cpu apa ya','cpu tuh apaan'],
 [/fotosintesis|karbon dioksida/i,'tolong jelasin fotosintessis dong','apa sih fotosintesis itu'],
 [/Fadhil/,'masih inget ga nama gue','nama gw siapa ya'],
 [/Issues/,'ada contoh konkretnya ga','boleh kasih misal yang simpel'],
 [/= 49|Hasilnya 49/,'brp 7 dikali 7','hitungin 7 kali 7 dong']
]
let ok=0,total=0
for (const [re,...queries] of cases)for(const q of queries){
 const history=[{q:'jelasin github',topic:'github',answer:'GitHub adalah layanan untuk proyek Git.'},{q:'namaku fadhil',answer:'Namamu Fadhil.'}]
 const [text]=answer(clean(q),history,'auto')
 if(re.test(text))ok++
 else console.log('Gagal',q,'=>',text.slice(0,42))
 total++
}
console.log('Parafrasa',ok,'/',total)
if(!process.argv[2])assert.equal(ok,total)
if(!process.argv[2]){
 const ask=(q,h=[])=>answer(clean(q),h,'auto')[0]
 for(const q of ['jangan bikin aku ketawa','aku nggak mau tebak-tebakan','ga usah bercanda'])assert.match(ask(q),/lewati/)
 assert.match(ask('ceritain sesuatu yang kocak'),/Kenapa komputer/)
 assert.match(ask('siapa pembuat Python'),/Guido/)
 assert.match(ask('javascript dibuat siapa'),/Brendan/)
 assert.match(ask('nama gw adalah Fadhil'),/Namamu Fadhil/)
 assert.match(ask('nama aku siapa'),/belum tahu/)
 assert.match(ask('nama kamu siapa'),/Fadhips/)
 assert.match(ask('kamu bisa buat gambar'),/Pixel dan Diffusion/)
 assert.match(ask('kamu bisa ngoding'),/kode Python/)
 assert.doesNotMatch(ask('apa kemampuan gpu'),/144 topik/)
 assert.doesNotMatch(ask('siapa nama ibu kamu'),/Aku Fadhips/)
 assert.doesNotMatch(ask('siapa nama saya'),/Namamu Siapa/)
}
