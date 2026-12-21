# Fadhips AI 1.0

Server teks lokal dengan bobot Fadhips 1.0. Setiap orang dapat menjalankan salinan sendiri. Paket sudah memuat model, tokenizer BPE, klasifikasi topik dan kode inferensi. Tidak ada API key di ZIP. Tidak memerlukan npm install, Python, Ollama, GPU, akun atau layanan cloud untuk menjalankan server.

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

Untuk uji cepat dengan Python 3, jalankan python3 contoh.py. Contoh membaca kunci dari file lokal dan hanya mengirim pertanyaan ke alamat loopback. Untuk menjalankan pengujian otomatis gunakan node --test test.js. Proses tes memakai direktori dan port sementara sendiri.

## Konfigurasi aplikasi klien

| Pengaturan | Nilai |
|---|---|
| Base URL | http://127.0.0.1:8787/v1 |
| Daftar model | GET /v1/models |
| Chat | POST /v1/chat/completions |
| Autentikasi | Authorization: Bearer diikuti spasi dan kunci lokal |
| Model | fadhips atau fadhips-raw |
| Streaming | Nonaktif |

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
- fadhips-raw menggunakan Transformer 1.057.552 parameter saja dari pesan terakhir. Model edukasi kecil ini bisa menghasilkan jawaban keliru. Batasi pertanyaan hingga 60 token BPE, sebaiknya di bawah 25 token agar tersedia ruang untuk jawaban.
- Kirim objek JSON hingga 32 KiB berisi model dan messages. Gunakan 1 sampai 25 pesan teks dengan role user atau assistant, maksimal 360 karakter per pesan. Pesan terakhir harus user. Hanya stream bernilai false yang boleh ditambahkan. Parameter lain, peran system, unggahan media, tools dan streaming tidak didukung.
- Respons 401 menandakan masalah autentikasi, 400 berarti format atau parameter salah, 413 berarti isi terlalu besar, dan 415 berarti tipe konten salah.

## Pengelolaan kunci

Satu kunci aktif per direktori konfigurasi. Kunci dibuat dengan 32 byte acak dari sistem operasi. Secara default akun OS yang sama memakai kembali ~/.config/fadhips-ai/api.key setelah restart, termasuk salinan proyek di folder berbeda. Pada Linux direktori baru bermode 700 dan file 600. Kunci tersimpan dalam bentuk yang bisa dibaca pemilik file. Di Windows lindungi dengan izin akun pengguna. Simpan kunci di sisi server milikmu, jangan tanam di frontend atau commit ke Git.

```bash
node server.js rotate
```

Perintah di atas menampilkan kunci baru dan membatalkan kunci sebelumnya untuk permintaan berikutnya. Perbarui aplikasi klien. Jika perlu dua profil independen dalam satu akun Linux, jalankan misalnya FADHIPS_HOME="$HOME/.config/fadhips-kedua" FADHIPS_PORT=8788 node server.js. Gunakan FADHIPS_HOME yang sama untuk perintah key atau rotate pada profil itu.

Alamat 127.0.0.1 hanya dapat diakses dari mesin yang menjalankan server. Orang lain cukup memperoleh ZIP bersih dan menjalankan salinannya. Tidak perlu memberikan kunci milikmu. Paket tidak menyediakan hosting terpusat, HTTPS publik, kuota atau pengelolaan akun. Jangan membuka port langsung ke internet.

## Isi paket

server.js menangani HTTP dan kunci. engine.js menghitung jawaban dengan JavaScript CPU. model/weights.json menyimpan tensor Transformer dalam Base64 float32 little-endian, pairs.json menyimpan aturan BPE, topik.json menyimpan pengenal topik, dan db.json berisi pasangan pertanyaan serta jawaban. Paket ini khusus inferensi. Untuk verifikasi di Linux jalankan sha256sum -c SHA256SUMS di folder hasil ekstraksi.
