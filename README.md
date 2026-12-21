![Fadhips AI — AI berbahasa Indonesia di laptopmu](docs/banner.png)

<p align="center">
  <a href="https://github.com/Fadhips/Fadhips-AI/raw/refs/heads/main/demo/Fadhips.html"><strong>Unduh demo offline</strong></a> ·
  <a href="#jalankan-api-lokal">Jalankan API</a> ·
  <a href="docs/API.md">Referensi API</a> ·
  <a href="training/README.md">Pelajari model</a>
</p>

# Fadhips AI

**Bagaimana sebuah AI menjawab “Apa itu fungsi?” dan mengapa ia kadang salah saat pertanyaannya diubah sedikit?** Fadhips AI mengajak kamu mengujinya langsung. Jalankan model bahasa kecil di CPU, lihat cara kalimat dipecah menjadi token, lalu bandingkan prediksi model dengan jawaban yang dibantu glosarium.

Fadhips AI dilatih dari bobot acak untuk belajar AI dalam bahasa Indonesia. Bobot, data latihan, kode inferensi, dan hasil pengujian tersedia di sini. Kamu bisa mulai dari satu file HTML atau membangun aplikasi sendiri di atas API lokal. Keduanya berjalan tanpa akun cloud dan tanpa biaya per permintaan.

## Coba dalam satu menit

1. [Unduh Fadhips.html](https://github.com/Fadhips/Fadhips-AI/raw/refs/heads/main/demo/Fadhips.html) dan buka file yang sudah tersimpan di Firefox atau Chrome. Tidak perlu memasang Python atau Node.js.
2. Di **Asisten lokal**, ketik `Apa itu fungsi?` kemudian `Contohnya?`. Perhatikan sumber jawaban yang muncul di sebelah nama Fadhips.
3. Pilih **Transformer murni**, ulangi pertanyaan pertama, lalu buka rincian token. Coba ubah susunan katanya dan amati hasilnya.

[![Percakapan tentang fungsi Python dengan contoh kode penjumlahan](docs/percakapan.png)](docs/percakapan.png)

### Studio media

Gambar segitiga, dengarkan nada 440 Hz, atau ikuti gerak sebuah objek selama delapan frame. Tiga model kecil yang dilatih dengan data sintetis akan memprediksi bentuk, rentang nada, dan arah gerak. Setiap model hanya mengenali kategori yang dilatih. Foto umum, ucapan, atau adegan kompleks bisa mendapat label yang keliru.

[![Studio media mengenali nada 440 Hz sebagai nada rentang sedang](docs/studio.png)](docs/studio.png)

> Demo browser memuat model sendiri dan bekerja tanpa server. Studio media hanya ada di demo. API di bawah menyediakan percakapan teks.

## Jalankan API lokal

Gunakan Node.js 18 atau lebih baru. Disarankan versi LTS yang masih didukung. Server hanya memakai modul bawaan Node.js.

```bash
git clone https://github.com/Fadhips/Fadhips-AI.git
cd Fadhips-AI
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
| `fadhips` | Memadukan model bahasa, pengenal topik, glosarium 84 topik, kalkulator, dan aturan konteks | Pertanyaan dasar AI, komputer, serta contoh kode Python |
| `fadhips-raw` | Memprediksi token berikutnya dari pesan terakhir dengan Transformer | Mengamati kemampuan dan kesalahan model secara langsung |

Server mendukung sebagian format Chat Completions OpenAI. Gunakan `GET /v1/models` untuk daftar model dan `POST /v1/chat/completions` untuk chat teks tanpa streaming. Riwayat dikirim oleh klien pada setiap permintaan. Server hanya mendengarkan di `127.0.0.1`.

**Jaga kunci tetap pribadi.** Setiap pengguna membuat kunci di perangkatnya. Jika kunci bocor, jalankan `node server.js rotate` dan perbarui klien. [Panduan autentikasi dan batas permintaan](docs/API.md) · [Contoh Python](contoh.py)

## Seberapa jauh model ini belajar?

Transformer memiliki **1.057.552 parameter**, tiga lapisan, empat kepala attention, dan konteks 64 token. Pelatihan berlangsung selama 2.000 langkah pada 961 pasangan pertanyaan dan jawaban. Model memakai tokenizer BPE berbasis byte yang dilatih dari data lokal.

| Uji Transformer murni | Jawaban persis sesuai acuan |
|---|---:|
| Contoh latihan | 961 dari 961 |
| Variasi pertanyaan pada topik yang dikenal | 33 dari 38 |
| Pertanyaan dengan susunan kata lebih bebas | 3 dari 20 |

Selisih ini menunjukkan keterbatasan model saat menghadapi bahasa yang berbeda dari pola latihan. Ketiga skor mengukur kecocokan teks persis pada set kecil. Skor tersebut tidak mengukur kecerdasan umum. Gunakan Fadhips sebagai sarana eksperimen dan periksa kembali jawaban penting.

## Telusuri kode

- [engine.js](engine.js) memecah teks, menghitung attention, dan memilih token keluaran di CPU.
- [server.js](server.js) menangani HTTP, autentikasi Bearer, dan validasi pesan.
- [model/](model/) berisi bobot serta kosakata untuk inferensi lokal.
- [training/](training/) berisi data, kode latihan PyTorch, dan contoh jawaban yang salah.
- [test.js](test.js) menguji dua profil terpisah, rotasi kunci, dan respons API. Jalankan dengan `node --test test.js`.

Dikembangkan oleh [Fadhips](https://github.com/Fadhips) untuk belajar cara kerja AI lewat eksperimen yang bisa diulang di laptop.
