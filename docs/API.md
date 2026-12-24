# Fadhips AI 3.2

Server lokal dengan Medium 3.2 opsional, bobot teks ringan 2.2, model kode 2.7 dan generator Fadhips Pixel serta Diffusion. Setiap orang dapat menjalankan salinan sendiri. Paket sudah memuat model, tokenizer BPE, klasifikasi topik dan kode inferensi. Tidak ada API key di ZIP. Tidak memerlukan npm install, Python, Ollama, GPU, akun atau layanan cloud untuk menjalankan server.

## Mulai di Linux Mint

Ekstrak ZIP. Buka terminal di folder utama proyek. Gunakan Node.js 18 atau lebih baru, sebaiknya versi LTS yang masih didukung. Jika belum tersedia di Mint 22, jalankan sudo apt install nodejs.

```bash
bash Mulai.sh
```

Di Windows atau macOS dengan Node.js, buka terminal di folder yang sama dan jalankan node server.js. Biarkan terminal tetap terbuka. Ctrl+C menghentikan server. Untuk memakai port lain di Linux, jalankan FADHIPS_PORT=8788 node server.js dan sesuaikan port klien.

Saat pertama kali berjalan secara interaktif, server menampilkan alamat lokal dan kunci acak berawalan fdh_. Jangan bagikan kunci atau tangkapan layarnya. Untuk melihat kembali, buka terminal kedua di folder yang sama.

```bash
node server.js key
```

Untuk uji cepat dengan Python 3, jalankan python3 contoh.py. Contoh membaca kunci dari file lokal dan hanya mengirim pertanyaan ke alamat loopback. Untuk menjalankan pengujian otomatis gunakan node --test test.js web.test.js. Proses tes memakai direktori dan port sementara sendiri.

## Konfigurasi aplikasi klien

| Pengaturan | Nilai |
|---|---|
| Base URL | http://127.0.0.1:8787/v1 |
| Gambar | POST /v1/images/generations |
| Daftar model | GET /v1/models |
| Chat | POST /v1/chat/completions |
| Autentikasi | Authorization: Bearer diikuti spasi dan kunci lokal |
| Model | fadhips atau fadhips-raw |
| Streaming | Opsional melalui SSE |

Contoh dengan curl di Linux. Buka terminal kedua di folder proyek.

```bash
KEY="$(node server.js key)"
curl -sS http://127.0.0.1:8787/v1/chat/completions \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"fadhips","messages":[{"role":"user","content":"Apa itu Python?"}]}'
unset KEY
```

Baca teks dalam choices[0].message.content. Field fadhips_source menjelaskan asal jawaban. Bentuk permintaan mengikuti sebagian format Chat Completions OpenAI. Tidak ada koneksi ke OpenAI. Gunakan klien backend atau desktop yang mengizinkan konfigurasi URL dan payload. Server tidak mengaktifkan CORS.

- fadhips memakai Transformer, kamus, kalkulator, contoh kode, klasifikasi topik dan aturan memori sederhana. Sertakan pesan sebelumnya dalam messages jika perlu. Tidak ada riwayat server antarpermintaan.
- `fadhips-code` memakai model kode lokal tanpa pencarian, eksekusi terminal atau penggantian dengan templat. Jika fitur belum dikenali, respons dapat meminta klarifikasi. Sertakan jawaban terakhir untuk perubahan halaman atau perulangan.
- `fadhips-medium` memakai Ollama di 127.0.0.1 port 11434. Impor bobot dengan `bash Mulai.sh --medium`. Pertanyaan bahasa biasa dinormalisasi ke huruf kecil. Teks literal dalam tanda kutip dan perintah kode yang dikenali tetap memakai ejaan asli. Permintaan contoh penggunaan fungsi Python bisa memakai satu pasangan user dan assistant sebelumnya. Pesan lain memakai masukan terbaru saja, termasuk jika web bernilai true. Konteks total 8.192 token, maksimal 80 token keluaran. Streaming membagi jawaban setelah inferensi selesai. Server mengembalikan 503 jika Ollama tidak tersedia dan 429 jika sedang sibuk. Endpoint browser /v1/medium dibatasi pada origin lokal dengan header X-Fadhips bernilai medium atau kunci API. Gunakan /v1/chat/completions untuk integrasi aplikasi.
- fadhips-raw menggunakan Transformer 5.228.400 parameter saja dari pesan terakhir. Model edukasi kecil ini bisa menghasilkan jawaban keliru. Konteks berisi 4.096 token. Dua penanda dipakai sebelum keluaran. Batas masukan 4.093 token BPE dan keluaran paling banyak 192 token atau sisa konteks. Sisakan setidaknya 192 posisi untuk jawaban dengan mengirim maksimal 3.902 token. Hanya satu inferensi mentah panjang di atas 128 token dapat berjalan bersamaan per server. HTTP 429 berarti server sedang menangani permintaan panjang lain.
- Kirim objek JSON hingga 128 KiB berisi model dan messages. Gunakan 1 sampai 101 pesan teks dengan role user atau assistant, maksimal 32.768 karakter per pesan dan 4.093 token pada pertanyaan terakhir. Pesan terakhir harus user. Tambahkan `"stream": true` untuk SSE atau hilangkan untuk JSON biasa. Parameter lain, peran system, unggahan media dan tools tidak didukung.
- Respons 401 menandakan masalah autentikasi, 400 berarti format atau parameter salah, 413 berarti isi terlalu besar, dan 415 berarti tipe konten salah.

## Pengelolaan kunci

Satu kunci aktif per direktori konfigurasi. Kunci dibuat dengan 32 byte acak dari sistem operasi. Secara default akun OS yang sama memakai kembali ~/.config/fadhips-ai/api.key setelah restart, termasuk salinan proyek di folder berbeda. Pada Linux direktori baru bermode 700 dan file 600. Kunci tersimpan dalam bentuk yang bisa dibaca pemilik file. Di Windows lindungi dengan izin akun pengguna. Simpan kunci di sisi server milikmu, jangan tanam di frontend atau commit ke Git.

```bash
node server.js rotate
```

Perintah di atas menampilkan kunci baru dan membatalkan kunci sebelumnya untuk permintaan berikutnya. Perbarui aplikasi klien. Jika perlu dua profil independen dalam satu akun Linux, jalankan misalnya FADHIPS_HOME="$HOME/.config/fadhips-kedua" FADHIPS_PORT=8788 node server.js. Gunakan FADHIPS_HOME yang sama untuk perintah key atau rotate pada profil itu.

Alamat 127.0.0.1 hanya dapat diakses dari mesin yang menjalankan server. Orang lain cukup memperoleh ZIP bersih dan menjalankan salinannya. Tidak perlu memberikan kunci milikmu. Paket tidak menyediakan hosting terpusat, HTTPS publik, kuota atau pengelolaan akun. Jangan membuka port langsung ke internet.

## Isi paket

server.js menangani HTTP dan kunci. engine.js menghitung jawaban dengan JavaScript CPU. model/weights.json menyimpan tensor Transformer dalam Base64 float32 little-endian, pairs.json menyimpan aturan BPE, topik.json menyimpan pengenal topik, dan db.json berisi pasangan pertanyaan serta jawaban. Folder training berisi materi eksperimen terpisah. Untuk verifikasi di Linux jalankan sha256sum -c SHA256SUMS di folder hasil ekstraksi.

## Streaming di v1.1

```bash
curl -N http://127.0.0.1:8787/v1/chat/completions \
  -H "Authorization: Bearer $(node server.js key)" \
  -H "Content-Type: application/json" \
  -d '{"model":"fadhips-raw","stream":true,"messages":[{"role":"user","content":"Apa itu CPU?"}]}'
```

Gabungkan teks dari choices[0].delta.content sampai menerima [DONE]. Mode murni mengirim potongan saat token dihasilkan. Mode Asisten memilih jawaban lengkap terlebih dahulu lalu mengirimkannya per kata.

## Gambar di v1.3

Hilangkan field model agar server memilih mesin berdasarkan objek. Untuk memilih secara eksplisit gunakan fadhips-diffusion bagi 12 objek baru atau fadhips-pixel bagi delapan objek lama dan lanskap tanpa objek. Jika model tidak cocok dengan kelas yang dipilih, server mengembalikan HTTP 400. Satu permintaan hanya menghasilkan satu objek utama.

```json
{"model":"fadhips-diffusion","prompt":"mobil merah di kota senja","size":"512x512","seed":42}
```


Gunakan endpoint POST /v1/images/generations dengan autentikasi Bearer yang sama seperti chat. Contoh dari folder proyek saat server aktif

```bash
curl -sS http://127.0.0.1:8787/v1/images/generations \
  -H "Authorization: Bearer $(node server.js key)" \
  -H "Content-Type: application/json" \
  -d '{"model":"fadhips-pixel","prompt":"rumah di danau dengan aurora","size":"512x512","seed":14}' \
  | python3 -c 'import sys,json,base64; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))' > rumah.png
```

prompt wajib diisi dengan maksimal 360 karakter. [Daftar kata kunci](../README.md#buat-gambar-offline) menjelaskan batasan model. Pilih size 128x128, 256x256, 512x512 (bawaan) atau 1024x1024. seed opsional berupa bilangan bulat antara 0 dan 4294967295. Jika kosong, server membuat seed acak. n hanya mendukung 1 dan response_format hanya b64_json. Respons JSON berisi model, seed, size, details dan data[0].b64_json. Decoder PNG memerlukan data Base64 yang sudah diubah menjadi byte. Permintaan yang tidak memiliki objek atau latar yang dikenali mendapat HTTP 400.

## Editorial 18+ di v1.4

Server biasa menolak kategori ini dengan HTTP 403. Untuk mengaktifkannya pada server lokal, hentikan proses sebelumnya dan jalankan `FADHIPS_ADULT=1 node server.js`. Daftar model kini memuat fadhips-editorial. Gunakan endpoint gambar yang sama dengan API key, dan setujui setiap permintaan secara eksplisit.

```json
{"model":"fadhips-editorial","prompt":"satin merah monokrom dekat","adult":true,"size":"512x512","seed":112}
```

Pilihan potret meliputi satin merah, neon biru, beludru hijau dan linen senja. Gunakan alami, hangat, dingin atau monokrom, serta dekat bila diinginkan. Gunakan nama tepat agar pilihan tidak ambigu. Jika tidak ada nama yang cocok, sistem memilih salah satu preset berdasarkan kata kunci atau memakai satin merah. Bidang nsfw bernilai true dan details.source bernilai preset untuk variasi editorial. Tampilkan peringatan kepada pengguna sebelum membuka hasil. Jalankan ulang tanpa FADHIPS_ADULT untuk mematikan mode ini. Pengaturan server terpisah dari konfirmasi browser dan berlaku untuk seluruh proses server.

Filter berbasis kata kunci hanya berlaku untuk endpoint gambar. Kategori eksplisit dan horor diblokir dengan HTTP 403. Potret preset bersumber dari assets/editorial.png. Isi aset dan metadata tidak dienkripsi.

Untuk pertanyaan lanjutan dalam mode fadhips, kirim pesan sebelumnya dalam messages. Contoh urutan pesan pengguna adalah “Jelaskan GitHub” lalu “Kasih contohnya dong”. Server tidak menyimpan percakapan antarpermintaan.

## Pengenal maksud 1.6

Model fadhips dapat mengirim fadhips_source seperti `MASSIVE · general_joke` jika hasil klasifikasi mendukung pemilihan respons. Klien tetap memakai endpoint dan kunci yang sama. Untuk mencoba daftar sementara, kirim “tambah apel ke daftar belanja”, lalu sertakan riwayat dan pesan “lihat daftar belanja”. Daftar dihitung dari 50 pesan pengguna terkini tanpa penyimpanan terpisah. Model fadhips-raw tetap memakai Transformer murni.

## Pencarian internet

Versi 1.11 juga mencari topik singkat seperti “Galaksi Andromeda” saat jawaban lokal tidak tersedia. Kegagalan koneksi atau pencarian dilaporkan dalam error.message dengan status 502.

Sejak 1.9, POST `/v1/chat/completions` dengan model `fadhips` memeriksa pertanyaan terakhir secara otomatis. Contoh isi JSON untuk mencoba pencarian tanpa perintah khusus.

```json
{"model":"fadhips","messages":[{"role":"user","content":"Apa itu Gunung Bromo?"}]}
```

Gunakan `"web":false` pada objek utama untuk mencegah akses internet, termasuk saat pesan diawali /cari. Hal ini dianjurkan untuk aplikasi dengan data pribadi. Filter otomatis bisa salah mengenali maksud dan tidak menjamin deteksi semua informasi pribadi. Pada hasil web, periksa sources, note dan retrieved_at. Mode fadhips-raw tetap offline.

Kirim POST ke `/v1/search` menggunakan kunci API lokal dan query 1–250 karakter. Contoh dari direktori proyek saat server berjalan di port bawaan.

```bash
curl -sS http://127.0.0.1:8787/v1/search \
  -H "Authorization: Bearer $(node server.js key)" \
  -H "Content-Type: application/json" \
  -d '{"query":"Gunung Bromo"}'
```

Jawaban berisi answer (kutipan utama), summary (hingga tiga kutipan bernomor), sources (title, url, snippet, provider), note dan retrieved_at dalam UTC. Perintah `/cari Gunung Bromo` pada pesan pengguna terakhir di `/v1/chat/completions` untuk model fadhips juga didukung. Hanya query yang dikirim keluar. Streaming mengirim satu blok jawaban setelah hasil tersedia.

Server membatasi tiga pencarian bersamaan. HTTP 400 menunjukkan masukan tidak valid, 429 berarti sibuk, dan 502 menunjukkan tidak ada sumber yang dapat digunakan. Jika satu penyedia gagal, sumber lain tetap dapat tampil. Perintah /cari tidak aktif pada fadhips-raw.

### Materi percakapan 1.10

Coba pesan “Apa arti gws?” dengan model fadhips dan web bernilai false. Sumber Transformer · sesuai materi menandai jawaban yang dihasilkan dan diperiksa terhadap materi. Materi lokal · percakapan berarti jawaban diambil dari acuan. Gunakan fadhips-raw untuk menilai keluaran murni tanpa pemeriksaan.

## Terminal 1.12

Gunakan POST `/v1/chat/completions` dengan autentikasi yang sama dan model `fadhips`. Contoh badan permintaan:

```json
{"model":"fadhips","web":false,"messages":[{"role":"user","content":"jalankan faktorial 6"}]}
```

Periksa `fadhips_source` dan isi respons. Eksekusi sukses menampilkan perintah, stdout dan kode keluar. Parameter web hanya mengatur pencarian. Untuk mematikan terminal pada seluruh server tetapkan FADHIPS_TERMINAL=0. Hanya satu kontainer per proses server yang boleh aktif, dengan batas tunggu klien Docker 25 detik. Daftar aksi ada di README. Model fadhips-raw hanya menghasilkan teks. Endpoint /v1/terminal khusus UI lokal menerima query melalui POST dengan Origin yang cocok dan X-Fadhips bernilai terminal atau autentikasi Bearer.

## Membaca dokumen via chat 2.0

Kirim pesan berikut ke endpoint chat biasa.

```json
{"model":"fadhips","web":false,"messages":[{"role":"user","content":"Berdasarkan teks: Toko buka setiap Senin. Libur hari Minggu. Pertanyaan: Kapan toko buka?"}]}
```

Asisten menampilkan kutipan dari pesan pengguna. Awali dengan `Ringkas teks:` untuk mengambil hingga tiga kalimat. Operasi ini berjalan lokal. Riwayat sesi Asisten dipisahkan dari batas konteks Transformer murni yang hanya menerima pesan terakhir.


## Konteks pencarian 2.1

Gunakan model fadhips dan kirim riwayat chat yang sama. Contoh permintaan:

```json
{"model":"fadhips","messages":[{"role":"user","content":"besok hari apa"},{"role":"user","content":"cari di internet"}]}
```

Perhitungan kalender mengikuti zona waktu server API. Setel TZ=Asia/Jakarta saat memulai server jika diperlukan. Untuk antarmuka web, kalender mengikuti zona waktu browser. Pencarian dapat memakai topik sebelumnya. Respons internet menyertakan search_query. Jika pencarian kalender gagal, pesan kesalahan HTTP 502 memuat tanggal yang dihitung lokal. Untuk percakapan pribadi gunakan web bernilai false.

## Bacaan dan pemahaman 2.8

Kirim teks dengan awalan “Rangkum:” melalui asisten biasa. Untuk pertanyaan lanjutan, sertakan kembali pesan asli dan jawaban dalam messages secara kronologis. Gunakan web=false untuk menonaktifkan pencarian otomatis. [Rincian dan batas](../training/LATIHAN-2.8.md).

## Kode lokal dan rujukan 2.7

Gunakan model `fadhips-code` atau `fadhips` dan kirim `coba buat kode html sederhana`. Isi `choices[0].message.content` berupa dokumen HTML tanpa pagar Markdown. Jika `fadhips_source` bernilai `Model kode · HTML`, tampilkan hasil sebagai teks dan tawarkan unduhan. Jangan sisipkan respons ke DOM sebagai HTML aktif. Kirim kembali pertanyaan dan jawaban di `messages` sebelum meminta “tambahkan tombol”. Tanpa pesan sebelumnya, API tidak mengetahui kode apa yang ingin diubah. Gunakan `web: false` untuk menonaktifkan pencarian sepenuhnya.


Versi 2.7 menerima hingga 50 pasangan pesan sebelumnya dan satu pesan baru dalam batas 128 KiB. Riwayat dan catatan browser tidak ikut tersimpan di server. Gunakan `web: false` untuk memproses teks lokal saja. Untuk penyuntingan, kirim teks asli sesudah titik dua, misalnya `perbaiki Python: pritn(42)`. Sumber `Edit lokal` menandakan penyuntingan berbasis aturan.

Ketika pencarian aktif, server dapat membaca paragraf sumber dokumentasi HTTPS dari developer.mozilla.org, docs.python.org, www.php.net, www.typescriptlang.org dan www.postgresql.org. Tautan lain tidak diambil otomatis. Peringatan perbedaan tahun menandai potensi perbedaan konteks dan tidak menentukan sumber mana yang benar.
