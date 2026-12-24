# Fadhips AI 2.8 · Memahami permintaan dan bacaan

Di Asisten otomatis dan lokal, coba “Rangkum: Nina juara lomba. Acara di Bogor.” Lanjutkan dengan “Siapa juaranya?” dan “Di mana acaranya?” dalam percakapan yang sama. Fadhips mengutip kalimat dari bacaan dan dapat merujuk sampai delapan pesan sebelumnya selama pembahasan tetap terhubung. Pencocokan kata bisa keliru untuk kata ganti, pertanyaan ambigu atau perubahan topik. Mode Transformer mentah dan mode kode tersendiri tidak menggunakan jalur ini.

## Data yang masuk pembaruan bobot

Angka di bawah menghitung contoh yang masuk proses pelatihan setelah penyaringan. Validasi dipisahkan dengan hash teks. Angka ini bukan jumlah percakapan unik atau jumlah jawaban yang dihafal.

| Sumber | Permintaan latih | Validasi | Bacaan latih | Validasi |
|---|---:|---:|---:|---:|
| INTISARI v5 | 47.105 | 5.084 | — | — |
| tegar1kemang/indonesian-chat | 65 | 3 | — | — |
| sahil2801/CodeAlpaca-20k | 17.891 | 2.013 | — | — |
| openai/gsm8k | 6.656 | 670 | — | — |
| OpenAssistant/oasst1 | 12.626 | 1.379 | — | — |
| HuggingFaceTB/smoltalk · smol-summarize | 2 | 0 | 14.529 | 1.632 |
| HuggingFaceTB/smoltalk · smol-rewrite | 3 | 0 | 14.445 | 1.621 |
| HuggingFaceFW/fineweb-edu | — | — | 4.391 | 485 |
| roneneldan/TinyStories | — | — | 4.211 | 489 |
| Opus sintetis, pesan pengguna | 12.309 | 1.399 | — | — |
| MASSIVE Indonesia | 9.875 | 1.084 | — | — |
| LorthGyu Dialogue | 869 | 107 | — | — |
| Aya Indonesia | 439 | 56 | — | — |
| Variasi lokal tambahan | 3.829 | — | — | — |
| **Jumlah** | **111.669** | **11.795** | **37.576** | **4.227** |

Lihat [sumber, revisi, lisensi dan SHA-256](sources28.json), [atribusi data lama](LATIHAN-2.0.md), [lisensi Apache](lisensi/Apache-2.0.txt), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [ODC-By](https://opendatacommons.org/licenses/by/1-0/) dan [CDLA-Sharing](https://cdla.dev/sharing-1-0/). SmolTalk memakai dua subset Apache 2.0 menurut kartu dataset. Singkatan pilihan dari [LorthGyu](LATIHAN-1.10.md) dan aturan lokal membantu normalisasi. UltraTerminal tetap digunakan lewat fungsi lama yang terbatas. Tidak ada perintah dataset yang dijalankan. Distribusi berisi model turunan dan kode, tanpa salinan mentah dataset.

INTISARI dan Tegar sebelumnya hanya ditinjau untuk evaluasi. Kali ini yang dipakai adalah pertanyaan pengguna. CodeAlpaca dan GSM8K mengajarkan bentuk permintaan kode dan hitungan. OASST1 memakai pertanyaan Inggris dan Indonesia yang disetujui. Pengulangan instruksi sistem SmolTalk disaring. Untuk bacaan, masing-masing subset SmolTalk dibatasi 18.000 pasangan awal, FineWeb-Edu 15.000 dokumen pertama dari satu berkas dan TinyStories 4 juta byte pertama. Berkas lain juga disaring berdasarkan panjang, pola data sensitif dan duplikat alfanumerik. Filter tidak menjamin semua data sensitif terdeteksi.

## Hasil dan batas

* Pengenal 10 maksud memakai TF-IDF kata dan potongan karakter, klasifikasi linear SGD dan bobot int8. Akurasi terhadap label otomatis sebesar 98,30% pada 11.795 contoh. Sebanyak 8.753 berlabel “lain”. Hanya 2 contoh belajar dan keduanya meleset. Kelas cerita dan lelah dilatih dengan variasi lokal tanpa validasi alami tersendiri. Skor ini mengukur kecocokan label heuristik, bukan kebenaran jawaban. Pesan yang mirip atau berasal dari satu dialog dapat muncul pada kedua sisi pembagian.
* Jaringan pembaca 8 → 16 → 1 dilatih pada 495.292 kalimat. Fitur mencakup posisi, panjang dan pengulangan kata. Targetnya kemiripan kata dengan ringkasan, penulisan ulang, judul atau kalimat penutup. Rata-rata F1 kata kalimat pilihan pertama terhadap acuan pada 4.227 dokumen adalah 0,245. Memilih kalimat pertama dokumen memberi 0,079. Ini ukuran tidak langsung, terutama karena sumber berbahasa Inggris. Pertanyaan lanjutan menggunakan pencocokan istilah lokal.
* [Panel pengembangan](eval28.cjs) meningkat dari 13/32 pada 2.7 menjadi 32/32 pada 2.8. Panel terlihat saat perbaikan dan dipakai untuk menyesuaikan aturan. Hasil mencakup pengaruh aturan dan model sekaligus. Uji tambahan mencakup pergantian topik, singkatan, negasi, hitungan ambigu dan pencegahan pencarian otomatis. Uji Chromium memeriksa bacaan, hitungan, unduhan kode, catatan dan ketiadaan permintaan eksternal pada skenario ini.
* Bobot Transformer bahasa dan generator kode tetap seperti [rilis sebelumnya](LATIHAN-2.7.md). Model baru membantu memilih tindakan, aturan memeriksa bahasa dan angka. Cakupan pembuatan program masih terbatas. Hitungan cerita terutama untuk dua bilangan bulat dan satu operasi. Penyuntingan formal memperluas singkatan terpilih.

## Reproduksi untuk pengembang

Siapkan Python 3.11+, PyArrow, NumPy, scikit-learn dan Node.js. Pakai direktori sementara di luar repositori dengan setidaknya 3 GB kosong. Ambil data lama sesuai laporan sebelumnya. Direktori LAMA memuat 2_train_split.jsonl, aya-id.json dan id-ID.jsonl. OPUS menunjuk full_train_no_reasoning.jsonl tanpa penalaran privat.

```bash
python training/fetch28.py DATA LAMA
python training/data28.py DATA LAMA OPUS
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python training/paham28.py DATA
python training/kemas_chat.py
node training/eval28.cjs
npm test
python training/browser27.py demo/Fadhips.html
```

Uji browser memakai Playwright dan Chromium. Jalankan di salinan kerja karena pelatihan menulis model kandidat. Bandingkan terhadap versi stabil dan uji prompt baru sebelum rilis.

Untuk menambah sumber, tinjau lisensi, privasi, kebenaran label dan pemisahan evaluasi terlebih dahulu. Tambahkan jalur JSONL yang sudah ditinjau setelah argumen OPUS pada data28.py. Setiap baris butuh source, license, approved bernilai true dan kind. Gunakan kind task dengan label dan prompt, atau passage dengan body dan reference. Penanda persetujuan adalah catatan peninjau. Program tidak memverifikasi hak penggunaan secara hukum. Periksa jumlah per sumber dari paham28.py, karena tidak semua baris akan lolos.
