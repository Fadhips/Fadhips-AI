# Fadhips AI 2.7 · latihan dan batas kemampuan

Rilis gabungan ini mencakup perubahan yang direncanakan untuk 2.4 hingga 2.7. Perhitungan aritmetika, penyuntingan teks, pengelolaan catatan dan penelusuran web memakai kode aplikasi. Dua pelatihan baru berjalan di CPU Cloud.

## Percakapan 2.4

Pengenal tambahan memakai TF-IDF karakter/kata dan LinearSVC, dengan 4.988 variasi lokal dan tujuh label. Kelasnya mencakup arti, contoh, penyederhanaan, dua rujukan urutan, pengulangan dan pesan lain. Model disimpan dalam model/konteks.json. Variasi dibuat dari frasa dasar dan imbuhan percakapan. Belum ada estimasi akurasi independen untuk percakapan bebas. Riwayat asisten mencakup maksimal 50 giliran pengguna. Chat baru tidak membaca sesi sebelumnya. Hanya catatan yang disimpan secara eksplisit dapat dipertahankan setelah tab ditutup. Catatan disimpan lokal tanpa enkripsi dan tidak menjadi data latihan.

## Kode 2.5

Model kode baru diinisialisasi dari nol. Masukan fitur ditentukan aturan bahasa, kemudian model memprediksi token satu per satu dari fitur dan 16 token kode terdahulu. Dua lapisan tersembunyi berukuran 1.536 dan 1.440. Jumlah parameternya 2.945.477, naik dari 159.187. Model bahasa 5.228.400 parameter memakai bobot rilis sebelumnya. Jumlah keduanya 8.173.877, tidak termasuk pengenal maksud dan model media. Konteks Transformer tetap 4.096 posisi, kosakata 8.192, keluaran hingga 192 token. Model kode memakai kosakata sendiri dan batas 384 langkah.

Latihan awal menggunakan 359 potongan Opus dengan filter dari [laporan 2.3](LATIHAN-2.3.md) dan lisensi [Apache 2.0](lisensi/Apache-2.0.txt). Latihan terarah mencakup 261 contoh dari tujuh bahasa. Ada 160 langkah awal dan 800 langkah terarah, 384 target token per langkah. Contoh kode dibentuk dari pola terbatas, tanpa pelatihan ulang seluruh data Opus atau UltraTerminal. Log disimpan di [latihan27.log](latihan27.log).

| Bahasa | Cocok persis pada contoh latihan |
|---|---:|
| HTML | 84/84 |
| CSS | 6/6 |
| Python | 44/44 |
| JavaScript | 37/37 |
| PHP | 37/37 |
| TypeScript | 37/37 |
| SQL | 16/16 |

Angka ini mengukur reproduksi data latihan. Semua kombinasi 2.3 yang dulu disisihkan ikut dilatih di 2.7. Jangan gunakan tabel untuk menilai kemampuan menghadapi proyek baru. Pengujian terpisah menjalankan 28 program sederhana dan dua kueri SQLite setelah mencocokkan hasil dengan program yang ditinjau. Pengujian menggunakan Python 3.12, Node 24 untuk JS dan TS, SQLite dalam memori dan PHP CLI 8.4.28. Untuk tes PHP di Cloud, paket Debian php8.4-cli dan libargon2-1 diekstrak ke direktori kerja sementara. Pengguna tidak perlu memasangnya untuk chat.

Pratinjau tersedia untuk HTML keluaran model. Iframe memakai sandbox allow-scripts tanpa akses origin induk dan kebijakan konten yang membatasi jaringan. HTML suntingan pengguna tidak menerima tombol pratinjau. Pengunduhan beberapa berkas memisahkan gaya dan skrip yang ada di halaman model. Periksa semua kode sebelum dijalankan. Penyuntingan mendukung penggantian teks, beberapa salah ketik dan tanda titik dua Python. Proyek bebas, perbaikan bug umum dan eksekusi otomatis kode pengguna tidak didukung.

## Penalaran 2.6

Parser aritmetika lokal menangani tanda kurung, prioritas operator dan pemeriksaan persamaan angka. Hasil menggunakan bilangan floating point. Soal belanja dan perbandingan berantai didukung dengan pola bahasa terbatas. Langkah yang ditampilkan merupakan perhitungan program.

## Pencarian 2.7

Asisten menyusun ringkasan ekstraktif dari maksimal tiga kutipan berbeda dengan nomor sumber. Perbedaan tahun ditandai bila masing-masing kutipan memuat satu tahun. Ini belum memverifikasi kebenaran sumber. HTML mandiri membaca ekstrak Wikipedia Indonesia. Server ZIP juga meminta hasil DuckDuckGo dan dapat membaca paragraf dari beberapa domain dokumentasi HTTPS yang diizinkan. Hasil lain hanya menyumbang cuplikan. Gangguan jaringan atau pembatasan penyedia dapat mengurangi hasil. Uji langsung di Cloud menghasilkan sumber Wikipedia dan DuckDuckGo untuk Universitas Sebelas April dan Gunung Bromo.

## Reproduksi

Gunakan salinan proyek. Skrip kemas_chat menulis ulang demo. Perintah pelatihan memerlukan Python, NumPy, PyTorch CPU dan scikit-learn. Data mentah Opus tidak dibundel. Gunakan versi tanpa penalaran dengan hash yang diperiksa skrip.

```bash
python training/konteks27.py
python training/kode27.py ../Reasoning87/full_train_no_reasoning.jsonl ../kandidat27
cp ../kandidat27/coder.json model/
python training/kemas_chat.py
python training/cek27.py
python training/fungsi27.py
npm test
python training/browser27.py demo/Fadhips.html
```

Untuk latihan terarah lanjutan, tambahkan model/coder.json sebagai argumen ketiga pada kode27.py dan gunakan kosakata yang kompatibel. Fungsi27 memerlukan PHP CLI dan Node 24. Browser27 memerlukan Chromium dan Playwright. Setiap pengujian sebaiknya dijalankan setelah pelatihan berhenti karena beban CPU dapat memperlambat API lokal.
