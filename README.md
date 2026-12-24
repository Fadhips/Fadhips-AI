![Fadhips AI — AI berbahasa Indonesia di laptopmu](docs/banner.png)

<p align="center">
  <a href="demo/Fadhips.html"><strong>Unduh demo offline</strong></a> ·
  <a href="#jalankan-api-lokal">Jalankan API</a> ·
  <a href="docs/API.md">Referensi API</a> ·
  <a href="training/README.md">Pelajari model</a>
</p>

# Fadhips AI 3.2 · Eksperimen Python

Belajar AI di laptop lewat percakapan bahasa Indonesia dan eksperimen gambar. [Demo HTML](#coba-dalam-satu-menit) menjalankan model bahasa kecil yang dilatih dari nol, Pixel dan Diffusion. Untuk mencoba Transformer baru, ekstrak ZIP dan pilih **2 · Medium**.

## Pilih instalasi di Linux Mint

Ekstrak paket. Dari direktori utama yang berisi server.js, jalankan perintah berikut.

```bash
bash Mulai.sh
```

| Pilihan | Fitur | Kebutuhan |
|---|---|---|
| **1 · Ringan** atau Enter | Chat, API, Pixel, Diffusion | Node.js 18+ untuk API. Tidak mengunduh model foto atau memasang Python. |
| **2 · Medium** | Chat eksperimental 26,75 juta parameter plus mode lama | Node.js 18+ dan [Ollama](https://ollama.com/download) aktif di komputer yang sama. Bobot sudah ada di ZIP. |
| **3 · Terminal** | Chat dan sembilan tindakan terisolasi | Node.js 18+, Docker Engine aktif, internet untuk unduhan image pertama |
| **0 · Keluar** | Membatalkan sebelum pemasangan | Tidak ada perubahan |

Untuk chat sehari-hari, mulai dengan **Asisten otomatis**. Mode ringan tetap tersedia melalui `bash Mulai.sh --ringan`. HTML mandiri memakai Transformer ringan dan fitur lama. Mode Medium memerlukan server lokal. Penghapusan studio foto tidak menghapus bobot yang pernah diunduh ke folder versi terdahulu.

## Fadhips Medium 3.2

**Cabang eksperimen.** Pada panel baru model ini naik dari 3/28 ke 20/28 untuk tugas Python pendek, tetapi kehilangan dua jawaban definisi dan mengalami kenaikan loss. Untuk percakapan sehari-hari gunakan [rilis stabil 3.1](https://github.com/Fadhips/Fadhips-AI/tree/main).

Di Medium, coba “buat fungsi kali python” lalu “contohnya”. Periksa kode sebelum menjalankannya.

[Hasil uji dan contoh kegagalan](training/LATIHAN-3.2.md) · [Unduh GGUF](https://github.com/Fadhips/Fadhips-AI/raw/refs/heads/experiment/medium-3.2/model/fadhips-27m.gguf)

HTML mandiri tetap versi ringan 3.0. Untuk memakai bobot Medium terbaru, jalankan peluncur dari folder versi 3.2.

| Model bahasa | Parameter | Lapisan | Konteks | Kosakata |
|---|---:|---:|---:|---:|
| Ringan | 5.228.400 | 5 | 4.096 | 8.192 |
| Medium | 26.745.216 | 8 | 8.192 | 16.384 |

Jalankan Ollama lokal terlebih dahulu. Di Linux, jika layanan belum aktif, jalankan `ollama serve` di terminal lain. Dari folder proyek, jalankan perintah berikut.

```bash
bash Mulai.sh --medium
```

Peluncur mengimpor GGUF lokal sebagai `fadhips-medium:3.2`. Buka alamat yang muncul di terminal. Pilih **Medium 27M · Ollama** untuk mencoba fungsi Python atau pindah ke **Asisten otomatis** untuk percakapan multigilir, kalkulator, kode dan pencarian. Medium dapat menyertakan satu giliran sebelumnya untuk pertanyaan tentang pemakaian fungsi. Jangan mengandalkan keluaran eksperimen ini untuk informasi penting. Kapasitas konteks mencakup jawaban dan format pesan. Aplikasi meminta Ollama menolak masukan yang melampaui batas. Jika ditolak, persingkat teks.

Untuk mencoba dari terminal tanpa Node.js, gunakan dua perintah ini dari folder yang berisi Modelfile.

```bash
ollama create fadhips-medium:3.2 -f Modelfile
ollama run fadhips-medium:3.2 "apa itu ram"
```

[Laporan pelatihan dan keterbatasan](training/LATIHAN-3.2.md) · [API lokal](docs/API.md)

## Yang baru di 2.8

Asisten mengenali lebih banyak variasi permintaan kode, singkatan dan soal cerita. Coba “Mau web profil warna ungu” atau “Python dong, tampilin angka genap sampai 8”.

Untuk membaca teks, kirim “Rangkum: Nina juara lomba. Acara di Bogor.” Lanjutkan dengan “Siapa juaranya?” dan “Di mana acaranya?” di chat yang sama. Jawaban mengutip teks secara lokal.

[Dua model baru, data pelatihan dan hasil uji](training/LATIHAN-2.8.md)

## Fitur 2.7

Versi ini menggabungkan empat pembaruan. [Laporan pelatihan, evaluasi dan keterbatasan](training/LATIHAN-2.7.md).

| Bagian | Coba di chat |
|---|---|
| 2.4 · Percakapan | “Namaku Dina” → “bukan Dina tapi Nisa” → “siapa namaku?” |
| 2.5 · Kode | “Buat HTML profil dengan tombol biru” → **Pratinjau** atau **Unduh proyek terpisah** |
| 2.6 · Penalaran | “2 + 3 * 4 = 20” atau “hitung (8 + 4) * 3 - 5” |
| 2.7 · Internet | “Apa itu Universitas Sebelas April?” → “di mana lokasinya?” |

Asisten memakai hingga 50 giliran dalam chat aktif. Pada **Catatan pribadi**, centang **Simpan catatan setelah tab ditutup** untuk menyimpan pasangan pertanyaan dan jawaban yang kamu pilih. Gunakan **Hapus semua catatan** untuk menghapusnya. Penyimpanan bergantung pada browser, alamat dan lokasi berkas HTML. Riwayat chat tidak otomatis disimpan. Hindari informasi sensitif.

## Model kode 2.7

Pilih **Model kode** untuk menulis kode tanpa pencarian internet. Asisten otomatis dan Lokal saja juga memakainya saat mengenali permintaan yang sesuai. Tombol **Salin kode** dan **Unduh** tersedia pada keluaran model. Periksa dahulu sebelum menjalankan berkas.

| Coba kirim | Lanjutan dalam chat yang sama |
|---|---|
| Coba buat kode HTML sederhana | Tambahkan CSS warna biru → tambah tombol |
| Buat HTML profil dengan formulir | Ganti warna jadi ungu |
| Bikin Python ganjil sampai 12 | Versi JS → ubah jadi genap → sampai 20 |
| Buat fungsi tambah Python | Ubah ke JavaScript |
| Buat kode CSS merah | |
| Buat fungsi tambah PHP | |
| Buat TypeScript genap sampai 12 | |
| Buat SQL hitung jumlah siswa | |
| Perbaiki Python: pritn(42) | |
| Ubah HTML ganti "Halo" jadi "Hai": &lt;h1&gt;Halo&lt;/h1&gt; | |

Model kode 2.945.477 parameter menghasilkan teks dari bobot lokal. Bahasa dan fitur yang diminta dipilih melalui aturan. Dukungan masih terbatas pada halaman demonstrasi, CSS dasar, fungsi aritmetika, contoh Python, JavaScript, PHP, TypeScript, SQL baca data dan perulangan sederhana. Pilihan batas akhir perulangan adalah 3, 5, 7, 8, 10, 12, 15 dan 20. Permintaan yang tidak dikenali dapat menghasilkan contoh yang tidak sesuai. Model ini belum mampu mengembangkan aplikasi bebas. **Transformer murni** tetap memakai model bahasa 2.2.

[Laporan model dan hasil pengujian 2.3](training/LATIHAN-2.3.md)

Coba **beda RAM dan SSD** → **yang kedua** → **contohnya**, atau **8 kali 7** → **tambah 4** → **bagi 3**. Untuk hitungan berantai, asisten memakai angka dari jawaban terakhir yang berbentuk “Hasilnya …”. Untuk materi belajar, asisten memeriksa keluaran model terhadap acuan lokal.

[Laporan pelatihan dan batas kemampuan 2.2](training/LATIHAN-2.2.md)

## Percakapan 2.1

Coba “besok hari apa” lalu “cari di internet”. Kalender memakai tanggal dan zona waktu perangkat. Pencarian lanjutan memakai tanggal lengkap. Nama hari berasal dari perhitungan lokal, termasuk saat sumber untuk tanggal tersebut tidak tersedia.

Asisten memeriksa hingga 50 giliran terakhir di chat aktif, termasuk giliran pencarian. “Tadi aku tanya apa?” dan “ulangi jawaban tadi” mengambil pesan terakhir. Jika rujukan tidak dikenali, sebutkan topiknya kembali. Pilih **Lokal saja** untuk data pribadi. Mode Transformer murni tetap memproses satu pesan.

## Model bahasa 2.0

| Komponen | 1.12 | 2.0 |
|---|---:|---:|
| Parameter Transformer | 1.558.960 | 5.228.400 |
| Kosakata BPE termasuk token kontrol | 1.024 | 8.192 |
| Konteks bersama untuk masukan dan keluaran | 64 | 4.096 |
| Lebar lapisan perantara | 576 | 1.280 |

Coba **Apa itu binary search?**, lalu **Contohnya?**. Untuk membaca dokumen di perangkat, pilih **Lokal saja** dan masukkan salah satu pola berikut.

- `Ringkas teks: Sekolah membuka perpustakaan. Jam buka pukul delapan. Pendaftaran gratis.`
- `Berdasarkan teks: Kelas A belajar di taman. Kelas B belajar di aula. Pertanyaan: Di mana kelas B belajar?`

Asisten memilih kalimat dari dokumen dengan pencocokan kata. Tombol perbandingan dan mode Transformer murni memperlihatkan kemampuan model tanpa acuan. Jumlah token yang tersedia terlihat di bawah kotak chat. Sisakan ruang untuk keluaran. Masukan 4.093 token hanya menyisakan satu token hasil. Inferensi mentah mendekati batas ini bisa memerlukan beberapa menit di CPU. Model tetap kecil dan dapat keliru.

[Laporan pelatihan, sumber data dan pengujian 2.0](training/LATIHAN-2.0.md)

## Terminal dari chat

Jalankan `bash Mulai.sh --terminal` dari folder ZIP di Linux dengan Docker aktif. Buka http://127.0.0.1:8787/ dan coba **jalankan faktorial 6**. Hasilnya 720. Pilihan 3 menyiapkan image Docker. Pilihan lain juga dapat memakai terminal jika image sudah ada. Untuk mematikan eksekusi gunakan `FADHIPS_TERMINAL=0 bash Mulai.sh --ringan`.

| Coba di Asisten otomatis atau Lokal saja | Hasil |
|---|---|
| cek versi python | Versi Python kontainer |
| jalankan pwd | Direktori kerja sementara |
| jalankan ls | Isi direktori sementara |
| jalankan hello world | Program sapaan |
| jalankan faktorial 6 | Faktorial dari bilangan 0–100 |
| jalankan fibonacci 7 | Deret hingga 50 suku |
| jalankan cek prima 97 | Uji bilangan prima |
| jalankan urutkan 9 2 5 | Urutan naik |
| jalankan statistik 2 4 9 | Rata-rata, median, minimum dan maksimum |

Transformer menghasilkan nama perintah dari frasa yang dinormalisasi. Server hanya menjalankan aksi yang cocok dengan daftar izin. Kode Python dari templat tetap menerima argumen bilangan bulat, maksimal 40 angka tujuh digit. Setiap permintaan menggunakan kontainer baru tanpa jaringan dan tanpa direktori laptop. Hasil dan kode ditampilkan di chat. HTML mandiri dan mode Transformer murni tidak menjalankan proses. Lihat [latihan dan evaluasi](training/LATIHAN-1.12.md).

## Riwayat 1.11

Transformer Fadhips bertambah dari 3 menjadi 5 lapisan dan dari 1.057.552 menjadi **1.558.960 parameter**. Model mendapat 2.300 langkah latihan tambahan dengan variasi panjang kalimat dan materi seperti GitHub, DNS dan gravitasi. [Lihat pelatihan, batasan dan skor per kelompok](training/LATIHAN-1.11.md).

Coba urutan berikut dengan mode bawaan **Asisten otomatis**.

1. Tulis “Apa itu RAM?” lalu “Jelasin lebih sederhana” untuk mencoba konteks lokal.
2. Ketik “Galaksi Andromeda”. Jika jawaban lokal tidak tersedia, Fadhips mencari kutipan dan tautan sumber. Saat perangkat offline, sambungkan ke internet lalu tekan **Coba lagi**.
3. Tulis “6 kali 7”. Fadhips kembali menghitung di perangkat tanpa mencari di internet.

## Riwayat model bahasa 1.10

Coba “Apa arti gws?”, “Aku mau curhat”, “Kapan PSSI didirikan?” atau “Apa itu prolog?”. Di bawah respons, gunakan **Bandingkan dengan Transformer** untuk melihat jawaban yang dihasilkan hanya dari bobot. Mode **Lokal saja** tetap bisa menjawab materi ini tanpa internet.

Otak bahasa menerima 2.000 langkah pelatihan lanjutan dari v1.9 dengan 59 istilah gaul dan adaptasi dialog serta instruksi berbahasa Indonesia. Jumlah parameter tetap 1.057.552. Versi ini memperluas variasi pertanyaan, tanpa memperbesar arsitektur atau meminta pengguna memasang paket baru. [Metode, data, lisensi dan hasil pengujian](training/LATIHAN-1.10.md).

Pada soal internal, kecocokan persis tanpa bantuan naik dari 63/78 menjadi 70/78 pada tiga set lama dan 2/25 menjadi 20/25 pada dialog. Untuk 59 istilah, dua susunan pertanyaan memberi hasil 50/59 dan 35/59. Pengujian ini memakai materi yang sudah dikenal dan belum mengukur percakapan umum.

## Pencarian otomatis

Ketik langsung di chat. Mode **Asisten otomatis** memilih cara menjawab setiap pesan. “Apa itu CPU?” memakai glosarium lokal. “Harga CPU terbaru” atau “Apa itu Gunung Bromo?” dapat memicu pencarian dan menampilkan kutipan beserta tautan sumber. Versi 2.1 mengenali tindak lanjut seperti “cari di internet”, “siapa pendirinya?” dan “di mana lokasinya?”. Kueri bisa menggunakan topik dari percakapan aktif. Penyedia menerima kueri pencarian tanpa transkrip atau jawaban sebelumnya.

Pilih **Lokal saja** untuk mencegah pencarian, terutama sebelum memasukkan informasi pribadi. Pengenalan informasi sensitif terbatas. Mode **Cari internet** tetap tersedia untuk memaksa pencarian. Mode **Transformer murni** selalu offline. Pengguna API dapat menonaktifkan pencarian dengan `"web":false`.

| Cara membuka | Pencarian yang tersedia |
|---|---|
| demo/Fadhips.html langsung | Wikipedia Indonesia melalui API publik, tergantung izin jaringan browser |
| `bash Mulai.sh --ringan` lalu http://127.0.0.1:8787/ | Wikipedia Indonesia dan cuplikan web umum dari halaman hasil DuckDuckGo |
| API lokal | [Pencarian otomatis dan POST /v1/search](docs/API.md#pencarian-internet) |

Fitur ini membandingkan hingga tiga kutipan berbeda dan menampilkan hingga empat tautan beserta waktu pengambilan. Periksa sumber, khususnya tanggal terbit. Kutipan dapat keliru atau kedaluwarsa. Waktu pengambilan bukan tanggal publikasi. Server dapat membaca paragraf dari hasil dokumentasi MDN, Python, PHP, TypeScript dan PostgreSQL lewat HTTPS. Situs lain hanya menyumbang cuplikan hasil pencarian. Pencarian umum dapat dibatasi oleh penyedia atau berhenti berfungsi jika struktur halaman berubah.

Hanya teks pencarian yang dikirim ke penyedia, tanpa riwayat atau API key lokal. Penyedia dapat melihat alamat IP dan metadata permintaan. Hindari memasukkan data pribadi. Cuplikan Wikipedia ditampilkan dengan atribusi dan [lisensi CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/). Pencarian tidak melatih ulang model.

## Asisten lokal dan sapaan

Lihat [tinjauan tiga dataset Indonesia](training/DATASET-17.md) untuk rencana pelatihan selanjutnya.

Sapaan seperti “hallo”, “hallooo 👋” dan “hai kak” dikenali di awal pesan. Coba “hallo, kamu bisa apa?” untuk langsung menanyakan kemampuan asisten.

Coba “kamu bisa apa?”, “km tuh jago ngapain aja?” atau “apa yg bs km bantuin buat aku”. Ketiganya mengarah ke panduan kemampuan. “Siapa pembuat Python?” mengarah ke informasi tentang Python, sedangkan “siapa pembuatmu?” menanyakan pengembang Fadhips.

Fadhips kini memakai pengenal parafrasa kecil yang dilatih dari 1.119 variasi lokal. Sistem juga menormalkan singkatan, memperbaiki beberapa salah ketik pada istilah glosarium, dan memeriksa kata penyangkalan untuk humor dan tebak-tebakan. [Uji 43 kalimat](training/uji_parafrasa.cjs) mencakup beberapa jalur jawaban ini. Kalimat ambigu, pertanyaan bertumpuk dan istilah di luar materi masih bisa gagal.

Untuk memperbarui demo mandiri, unduh riwayat yang ingin disimpan sebelum menutup tab lama. Simpan HTML baru dan buka ulang. Periksa label **Otomatis · 3.0** di kanan atas. Halaman lama tidak memperbarui dirinya sendiri.

Ketik “bisa apa saja?” atau “bisa ngapain aja?” untuk melihat kemampuan dan contoh pertanyaan. Label Offline berarti chat berjalan di perangkat tanpa koneksi internet.

Pengenal maksud baru dilatih dengan 11.514 ucapan bahasa Indonesia dari [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) oleh Jack FitzGerald dkk. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Bobot sudah ada di demo HTML dan API. Tidak perlu mengunduh dataset atau memasang Python untuk chat.

| Coba ketik | Lanjutkan dengan |
|---|---|
| Bikin aku ketawa | Lagi |
| Main tebak-tebakan | Sisir |
| Tambah susu ke daftar belanja | Lihat daftar belanja |
| Jam berapa di Bali? | Jam berapa di London? |
| Dua puluh lima persen dari seratus | Tujuh kali sembilan |
| Rekomendasi film | Yang lain |

Daftar belanja dan tugas mengikuti 50 pesan pengguna terbaru termasuk permintaan saat ini. Waktu berasal dari perangkat yang menjalankan Fadhips. Asisten tidak membuat alarm. Mode otomatis bisa mencari cuplikan berita dan cuaca, tanpa jaminan bahwa datanya terkini. Model mengenali 60 label maksud dan memperoleh 84,1% pada uji klasifikasi MASSIVE. Hanya sebagian label memiliki fungsi lokal. [Metode, atribusi dan hasil uji](training/MASSIVE.md).

### Fitur yang tetap tersedia dari versi 1.5

- Tanyakan “Apa itu GitHub?” lalu “Kasih contohnya dong”. Coba juga “Apa itu RAM?” lalu “Bedanya sama SSD?”.
- Hitung “12,5% dari 80”, “2 jam berapa menit” atau “median dari 1 3 5 9”.
- Coba “Hobiku melukis” lalu “Apa hobiku?”. Memori memeriksa hingga 50 pertanyaan terbaru di chat aktif. Klien API perlu menyertakan riwayatnya. Hindari menuliskan data sensitif.
- Pengenal topik baru dilatih dari nol pada 6.862 contoh klasifikasi, termasuk variasi sintetis. Glosarium bertambah dari 84 menjadi 144 topik. Jawaban memadukan pengenal topik, materi lokal, contoh dan aturan percakapan. Bobot Transformer murni tetap sama.
- Uji Asisten lokal mencakup [25 skenario fitur](training/uji_chat.cjs) dan 78 pertanyaan lama. Semua lolos setelah penyesuaian. Kasus ini digunakan selama pengembangan, sehingga hasilnya tidak mengukur akurasi pada pertanyaan bebas. Pertanyaan kompleks atau di luar materi masih bisa salah dipahami.

## Buat gambar offline

Buka [demo/Fadhips.html](demo/Fadhips.html) di browser. Klik **Buat gambar** dan pilih contoh di tab **Diffusion** atau **Pixel**. Bisa juga langsung tulis `buat gambar kucing jingga di tepi danau saat senja` di chat. Klik **Variasi** untuk komposisi baru, **Ubah prompt** untuk mengganti warna, dan **Unduh PNG** untuk menyimpan. Gunakan seed 12 untuk mengulangi contoh kucing di bawah dengan prompt yang sama.

Coba **mobil merah di kota senja** dengan seed **42**. Buka **Lihat proses diffusion** di bawah gambar. Tampilan menampilkan empat cuplikan antara dan satu siluet akhir. Langit dan warna ditambahkan setelah objek selesai.

![Dua belas contoh Diffusion](docs/diffusion.png)

**Diffusion** menghasilkan satu objek 32 × 32 dari noise Gaussian dalam 20 langkah DDIM. Model dilatih dari bobot acak pada 6.000 sampel sintetis. Bentuk dasar berulang dan seed berbeda kadang menghasilkan siluet identik. Pilihan objek baru meliputi mobil, robot, UFO, ikan, hantu, apel, hati, bintang, bunga, planet, cangkir dan kepiting.

![Galeri ilustrasi Fadhips Pixel](docs/galeri.png)

| Bagian | Pilihan |
|---|---|
| Pixel | kucing, kelinci, rumah, roket, jamur, perahu, mercusuar, kastel |
| Latar | hutan, danau, laut, pantai, gunung, kota |
| Cahaya | pagi, siang, senja, malam, aurora |
| Tambahan | salju, warna objek seperti merah, biru, hijau, ungu, jingga atau putih |
| Ukuran | 128, 256, 512 atau 1.024 piksel persegi |

Model **Fadhips Pixel** belajar menghasilkan bagian objek dari label dan dua nilai variasi. Kode memilih label memakai kata kunci, lalu menggambar langit, lanskap dan pencahayaan secara prosedural. Tanpa objek, hanya lanskap yang dibuat. Kata lain bisa diabaikan. Jika ada beberapa objek, hanya satu yang dipilih sesuai prioritas kategori. Gaya dibatasi pada ilustrasi pixel art. Resolusi asli komposisi 128 × 128, ukuran ekspor yang lebih besar memperbesar piksel tanpa menambah detail.

Server lokal juga menyediakan [API gambar](docs/API.md#gambar-di-v13). Untuk menguji endpoint, jalankan `python3 contoh_gambar.py` dari terminal kedua. Hasil disimpan dalam mobil-42.png.

## Bandingkan mode chat


Buka **demo/Fadhips.html**. Ketik “Boleh tahu apa itu boolean?” dan klik **Bandingkan dengan Transformer** di bawah jawaban. Mode Transformer murni juga menyediakan perbandingan dengan Asisten.

![Perbandingan dua mode](docs/bandingkan.png)

**Bagaimana sebuah AI menjawab “Apa itu fungsi?” dan mengapa ia kadang salah saat pertanyaannya diubah sedikit?** Fadhips AI mengajak kamu mengujinya langsung. Jalankan model bahasa kecil di CPU, lihat cara kalimat dipecah menjadi token, lalu bandingkan prediksi model dengan jawaban yang dibantu glosarium.

Model bahasa Fadhips AI dilatih dari bobot acak untuk belajar AI dalam bahasa Indonesia. Bobot, data latihan, kode inferensi, dan hasil pengujian tersedia di sini. Kamu bisa mulai dari satu file HTML atau membangun aplikasi sendiri di atas API lokal. Keduanya berjalan tanpa akun cloud dan tanpa biaya per permintaan.

## Coba dalam satu menit

1. [Unduh Fadhips.html](demo/Fadhips.html) dan buka file yang sudah tersimpan di Firefox atau Chrome. Tidak perlu memasang Python atau Node.js.
2. Di **Asisten otomatis**, ketik `Apa itu fungsi?` kemudian `Contohnya?`. Perhatikan sumber jawaban yang muncul di sebelah nama Fadhips.
3. Pilih **Transformer murni**, ulangi pertanyaan pertama, lalu buka rincian token. Coba ubah susunan katanya dan amati hasilnya.

[![Percakapan tentang fungsi Python dengan contoh kode penjumlahan](docs/percakapan.png)](docs/percakapan.png)

### Studio media

Gambar segitiga, dengarkan nada 440 Hz, atau ikuti gerak sebuah objek selama delapan frame. Tiga model kecil yang dilatih dengan data sintetis akan memprediksi bentuk, rentang nada, dan arah gerak. Setiap model hanya mengenali kategori yang dilatih. Foto umum, ucapan, atau adegan kompleks bisa mendapat label yang keliru.

[![Studio media mengenali nada 440 Hz sebagai nada rentang sedang](docs/studio.png)](docs/studio.png)

> Demo browser memuat model sendiri dan bekerja tanpa server. Studio media hanya ada di demo. API menyediakan percakapan teks dan pembuatan gambar.

## Jalankan API lokal

Gunakan Node.js 18 atau lebih baru. Disarankan versi LTS yang masih didukung. Server hanya memakai modul bawaan Node.js.

```bash
# Dari direktori utama repositori
node server.js
```

Saat pertama kali dijalankan di terminal, server membuat kunci acak dan menampilkan endpoint. Biarkan server aktif. Buka terminal kedua di folder proyek untuk mengirim pertanyaan pertama.

```bash
curl -sS http://127.0.0.1:8787/v1/chat/completions \
  -H "Authorization: Bearer $(node server.js key)" \
  -H "Content-Type: application/json" \
  -d '{"model":"fadhips","messages":[{"role":"user","content":"Apa itu Python?"}]}'
```

Teks di `choices[0].message.content` akan berisi **“Python adalah bahasa pemrograman.”** Field `fadhips_source` menunjukkan asal jawaban.

| Pilihan | Cara menjawab | Cocok untuk |
|---|---|---|
| `fadhips` | Memadukan model bahasa, pengenal topik, glosarium 144 topik, kalkulator, dan aturan konteks | Pertanyaan dasar AI, komputer, serta contoh kode Python |
| `fadhips-medium` | Transformer 26,75M melalui Ollama lokal, satu pesan | Eksperimen GGUF |
| `fadhips-raw` | Memprediksi token berikutnya dari pesan terakhir dengan Transformer | Mengamati kemampuan dan kesalahan model secara langsung |

Server mendukung sebagian format Chat Completions OpenAI. Gunakan `GET /v1/models` untuk daftar model dan `POST /v1/chat/completions` untuk chat teks dengan JSON atau streaming SSE. Riwayat dikirim oleh klien pada setiap permintaan. Server hanya mendengarkan di `127.0.0.1`.

**Jaga kunci tetap pribadi.** Setiap pengguna membuat kunci di perangkatnya. Jika kunci bocor, jalankan `node server.js rotate` dan perbarui klien. [Panduan autentikasi dan batas permintaan](docs/API.md) · [Contoh Python](contoh.py)

## Seberapa jauh model ini belajar?

Transformer 2.0 memiliki **5.228.400 parameter**, lima lapisan, empat kepala attention, dan konteks 4.096 token. Setelah 2.000 langkah pada 961 pasangan dasar, versi 1.1 melanjutkan pelatihan selama 1.000 langkah dari bobot versi 1.0 pada kumpulan 9.492 contoh termasuk variasi sintetis. Model memakai tokenizer BPE berbasis byte yang dilatih dari data lokal.

| Pertanyaan | v1.0 | v1.1 |
|---|---:|---:|
| Variasi awal | 33/38 | 35/38 |
| Kalimat bebas awal | 3/20 | 17/20 |
| Kalimat bebas tambahan | 0/20 | 11/20 |

Skor menghitung jawaban Transformer murni yang cocok persis dengan teks acuan. Ketiga set kecil dipisahkan dari data pelatihan, tetapi topik dan jawabannya sudah dikenal. Set lama dipakai saat pengembangan, sehingga skor tidak mewakili kemampuan percakapan umum. Periksa [keluaran lengkap kedua versi](training/perbandingan.json) untuk melihat kesalahan.

## Filter gambar dan editorial 18+

Buka **demo/Fadhips.html → Buat gambar → NSFW 18+**. Kategori dewasa terkunci sampai pengguna mengonfirmasi usia 18 tahun atau lebih. Mode ini opsional, tanpa horor, dan aktif hanya di tab saat ini. Pilih satu potret, nuansa, bingkai dan ukuran, lalu tekan **Buat variasi**. Di hasil, gunakan **Matikan & hapus** untuk membuang seluruh entri 18+ di sesi, termasuk di chat lain. PNG yang telah diunduh tetap di perangkat. Riwayat JSON melewatkan entri editorial.

Empat potret realistis tokoh fiktif dewasa berpakaian lengkap disiapkan dengan ImageGen. Fadhips mengatur warna, pencahayaan dan potongan gambar secara lokal. Pose, identitas dan pakaian sudah ditentukan. Mode ini tidak melatih model baru dan tidak memerlukan koneksi ke ImageGen saat dipakai. Model Pixel dan Diffusion tetap tersedia terpisah.

Filter lokal memeriksa kategori dan kata kunci prompt gambar. Filter bisa salah memblokir atau melewatkan kata. Tidak ada analisis visual unggahan, verifikasi identitas, pemeriksaan usia independen atau moderasi semua percakapan. Aset tertanam dalam HTML serta tersedia di folder assets. Penguncian antarmuka tidak mengenkripsi aset. Mode ini tidak ditujukan sebagai kontrol orang tua. Jangan gunakan jika perangkat memerlukan kontrol akses terverifikasi.

## Telusuri kode

- [engine.js](engine.js) memecah teks, menghitung attention, dan memilih token keluaran di CPU.
- [server.js](server.js) menangani HTTP, autentikasi Bearer, dan validasi pesan.
- [model/](model/) berisi bobot serta kosakata untuk inferensi lokal.
- [training/](training/) berisi data, kode latihan PyTorch, dan contoh jawaban yang salah.
- [test.js](test.js) menguji dua profil terpisah, rotasi kunci, dan respons API. Jalankan dengan `node --test test.js web.test.js`.

Dikembangkan oleh [Fadhips](https://github.com/Fadhips) untuk belajar cara kerja AI lewat eksperimen yang bisa diulang di laptop.
