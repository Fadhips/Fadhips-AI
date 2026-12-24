# Fadhips Medium 3.0

Model eksperimen ini memakai arsitektur decoder yang kompatibel dengan Llama. Semua parameter diinisialisasi secara acak. Ollama menjalankan hasil pelatihan lokal. Model ringan 5.228.400 parameter tetap tersedia bagi pengguna HTML dan Asisten otomatis. Model kode, pemahaman, Pixel dan Diffusion tetap terpisah. Studio SD-Turbo dan pemasangnya sudah dihapus dari paket.

## Arsitektur

| Komponen | Ukuran |
|---|---:|
| Parameter bahasa Medium | 26.745.216 |
| Lapisan | 8 |
| Dimensi representasi | 384 |
| Kepala perhatian | 6 |
| Dimensi SwiGLU | 1.024 |
| Tokenizer BPE SentencePiece dengan byte fallback | 16.384 |
| Konteks termasuk format dan jawaban | 8.192 |
| Format | GGUF, matriks FP16, normalisasi FP32 |

## Data dan pengukuran

Tokenizer baru memakai teks latihan lokal, contoh Aya Indonesia dan pertanyaan hasil penyaringan [data 2.8](LATIHAN-2.8.md) dari INTISARI, Tegar, MASSIVE, CodeAlpaca dan LorthGyu Dialogue. Data tokenizer dan data untuk prediksi token memiliki fungsi berbeda. Kosakata juga dibentuk dari teks yang digunakan dalam validasi sehingga metrik ini hanya diagnostik.

Untuk pelatihan bahasa tersedia 1.748 pasangan setelah deduplikasi dan batas panjang 192 token per pasangan. Bahannya meliputi 908 pasangan dasar, 378 dari [Aya](LATIHAN-1.10.md), 204 tugas kode lokal, 141 dialog dan 117 contoh glosarium. Sebanyak 91 pasangan lain dipisahkan berdasarkan hash pertanyaan. Tiap langkah mengolah enam blok dengan 63 posisi prediksi per blok. Blok padat dipotong tanpa menambah padding. Penanda awal dan akhir memisahkan contoh.

## Hasil eksperimen

Checkpoint langkah 100 dipilih untuk rilis CPU ini dari jadwal laju belajar 1.100 langkah. Pelatihan penuh berhenti setelah checkpoint tersebut. Dari 64.574 token yang tersedia, model membaca 38.400 posisi dengan 37.800 target prediksi. Urutan itu mencakup awal 1.028 contoh, yakni 526 dasar, 230 Aya, 120 kode, 82 dialog dan 70 glosarium. Contoh terakhir dapat terpotong. Ini pelatihan awal. Sisa data belum seluruhnya berpengaruh pada bobot bahasa.

Nilai cross-entropy pada 630 target pertama dari blok validasi tetap turun dari 9,7339 menjadi 2,9975. Penyesuaian proyeksi pertama pada 96 pertanyaan menghasilkan 8,3508 setelah ekspor sehingga ditolak. Versi terpilih membatasi perubahan proyeksi dengan regularisasi dan konteks pelatihan lain. Pada 310 posisi jawaban dari 40 pertanyaan latihan, kecocokan token berikutnya dengan awalan benar naik dari 29,68% menjadi 98,39%. Nilai validasi GGUF menjadi 2,9524. Metrik ini untuk pemilihan kandidat, bukan akurasi percakapan atau hasil uji buta. Seluruh parameter dilatih dalam putaran utama. Tahap terakhir hanya mengubah sebagian baris proyeksi keluaran.

Uji Ollama 0.40.25 CPU membaca 26.745.216 parameter dan delapan lapisan. Uji sintetis menerima 8.191 token masukan lalu menghasilkan satu token. Ini memverifikasi alokasi konteks. Blok latihan yang pendek belum mengajarkan pengambilan fakta jarak jauh. Mode Medium memproses pesan terbaru saja. Gunakan Asisten otomatis untuk riwayat percakapan.

Pada uji perintah langsung, model menjawab “halo”, “siapa kamu”, “apa itu ram”, “apa itu python” dan “apa itu cpu” sesuai contoh latihan. “Menurutmu apa itu RAM” malah dijawab dengan definisi token. “Buat kode python halo” menghasilkan pengulangan. Gunakan Model kode untuk tugas pemrograman. Pengujian browser mengonfirmasi perpindahan antara Medium dan Lokal. Pengujian HTTP mencakup penolakan akses tanpa kunci, jawaban JSON, dan streaming. Uji regresi lama serta pengujian khusus penghubung Ollama lulus.

## Cara mengulang

Pakai Python 3.12 di lingkungan terpisah dengan dependensi [requirements30.txt](requirements30.txt). Pelatihan awal memakai PyTorch CPU, dua thread, seed 301 dan AdamW. Untuk membuat tokenizer, siapkan task.jsonl melalui data28.py dan berkas aya-id.json dari proses [Aya](LATIHAN-1.10.md). Gunakan salinan kerja karena ekspor menulis bobot kandidat.

```bash
mkdir -p kandidat
python -u training/medium30.py kandidat DATA/task.jsonl LAMA/aya-id.json 100
cp kandidat/vocab.model model/vocab30.model
python training/align30.py kandidat
python training/export30.py kandidat model/fadhips-27m.gguf
python training/valid30.py LAMA/aya-id.json
ollama create fadhips-medium:3.0 -f Modelfile
python training/check30.py
npm test
```

Untuk melanjutkan dari rilis, pakai kembali kosakata. Ubah seed pengacakan setiap putaran agar contoh yang sama tidak selalu berada di awal. Perintah berikut membaca parameter GGUF dan memulai optimizer baru. Argumen DATA/task.jsonl tidak dibaca saat kosakata sudah tersedia dan bobot dimuat kembali.

```bash
mkdir -p kandidat
cp model/vocab30.model kandidat/vocab.model
FADHIPS_SEED=302 python -u training/medium30.py kandidat DATA/task.jsonl LAMA/aya-id.json 100 model/fadhips-27m.gguf
```

Lanjutkan dari langkah align30.py, bandingkan model terhadap bobot rilis, lalu uji lewat API dan browser sebelum publikasi. Pemasangan normal tidak memerlukan Python atau dataset latihan.
