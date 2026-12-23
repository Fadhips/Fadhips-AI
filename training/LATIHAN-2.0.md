# Fadhips AI 2.0 · latihan dan pengukuran

Bobot dasar [1.12](https://github.com/Fadhips/Fadhips-AI/tree/ebf3318dbd09f7a2192553b2083ec04b70c20658) berasal dari Transformer kecil buatan Fadhips. Tidak ada bobot model bahasa pihak ketiga. Jumlah parameter berikut khusus Transformer teks.

| Bagian | Parameter |
|---|---:|
| Embedding 8.192 × 144 | 1.179.648 |
| Posisi 4.096 × 144 | 589.824 |
| Lima blok, empat kepala, lebar perantara 1.280 | 2.270.800 |
| Normalisasi dan proyeksi keluaran | 1.188.128 |
| Total | 5.228.400 |

Konteks 4.096 adalah kapasitas gabungan satu permintaan Transformer. Token awal dan penanda jawaban memakai dua posisi. Batas prompt 4.093 menyisakan satu token keluaran. Batas keluaran mandiri 192 token. Model belum andal untuk penalaran panjang. Asisten memakai kutipan lokal terpisah untuk membaca dokumen dan acuan yang dikurasi untuk topik tertentu.

## Data dan cara kerja

Semua sumber berikut berkontribusi pada BPE dan representasi token dari statistik kemunculan bersama. Korpus terdiri dari 21.638 baris, 22.980.252 token. Tokenizer mempertahankan 1.024 ID lama dan menambah 7.168 gabungan. Token kontrol dihitung dalam kosakata.

| Sumber | Pemakaian |
|---|---|
| [Opus sintetis oleh angrygiraffe](https://huggingface.co/datasets/angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k/tree/f0330e0ca46469b3928adef18c2b55f9476d6bd3), [Apache 2.0](lisensi/Apache-2.0.txt) | 8.706 percakapan tanpa tag penalaran. Semua 14.253 pasangan menyumbang masing-masing satu potongan untuk prediksi token. Pesan sistem tidak digunakan. Varian dengan penalaran sintetis tidak digandakan. Data sumber belum ditinjau manual secara menyeluruh. [Materi Indonesia](opus2.txt) ditulis ulang dari 11 entri untuk sepuluh topik. Nomor sumber dimulai dari nol. |
| [Aya dan dua dataset LorthGyu](LATIHAN-1.10.md) | 786 baris train Indonesia, 468 istilah gaul dan 135 dialog train. Potongan untuk latihan bahasa dan acuan lama yang sudah dikurasi. Lihat [lisensi MIT](lisensi/MIT-LorthGyu.txt) dan [Apache 2.0](lisensi/Apache-2.0.txt). |
| [MASSIVE 1.1 id-ID](MASSIVE.md), FitzGerald dkk., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 11.514 ujaran train tanpa metadata pribadi. Pengenal 60 maksud dari versi lama tetap digunakan. Ujaran tidak diperlakukan sebagai jawaban chatbot. |
| [UltraTerminal oleh harness-hub](LATIHAN-1.12.md) | 29 instruksi hard dari train berlabel Apache 2.0 dan training_admissible=true, khusus materi media, data dan simulasi terpilih. Pelajaran dan tindakan terminal lama dilatih ulang. Katalog lengkap tetap terpisah. Tidak ada klaim model bisa menjalankan semua tugas. |
| Data lokal Fadhips | Latihan ulang pertanyaan lama, konsep teknis dan pemilihan perintah. Klasifikasi topik, parafrasa, generator gambar, studio media dan pencarian web tetap bekerja secara terpisah. |
| Sampel tambahan dan validasi | [Audit](audit2.json) menghitung perubahan panjang token pada berkas lain termasuk Intisari, Tegar dan data validasi. Satu baris JSON rusak dilewati. Sampel ini hanya digunakan untuk pengukuran. |

Dengan tokenizer baru, median panjang pasangan Opus turun dari 2.265 menjadi 1.495 token. Sebanyak 14.196 pasangan muat dalam 4.096 posisi dan 57 lebih panjang. Angka baru dihitung dari teks asli setiap pasangan ditambah tiga penanda. Audit 1.12 menormalisasi pertanyaan. Angka ini bukan jumlah pasangan yang dilatih utuh.

## Tahap pelatihan

1. [Korpus](korpus2.py) dan [ekspansi](latih2.py). Proyeksi PPMI memakai tetangga hingga empat token untuk menginisialisasi embedding baru. Baris posisi baru mula-mula mengulang posisi lama dengan tambahan sinus. Koordinat lama dibekukan. Ada 490 langkah dari 15.671 jendela pendek dengan maksimal sepuluh sasaran per jendela dan empat langkah tambahan pada urutan 4.096 token dengan 96 sasaran per urutan.
2. [Penyelarasan](selaras2.py). Latihan multibahasa awal merusak keluaran lama. Kontribusi awal jalur tambahan dikurangi dan bagian baru dilatih 400 langkah pada campuran Indonesia, materi teknis dan tindakan.
3. [Percakapan](cakap2.py). Semua lapisan dilatih 500 langkah lagi. Kosakata masukan tetap 8.192. Untuk mempertahankan gaya keluaran acuan lama, tahap terakhir menyandikan target dengan bagian BPE lama dan menghitung loss atas 1.024 kelas ini. Saat inferensi seluruh 8.192 logit tersedia.

Total 1.394 langkah optimisasi. Pelatihan memakai CPU dan potongan terbatas. [Log](latihan2.log) membedakan setiap tahap. Tidak ada pelatihan dari chat pengguna atau hasil pencarian internet.

## Evaluasi

[Hasil per kelompok](hasil2.json) mencantumkan skor 1.12, skor 2.0, dan jumlah soal. Panel tetap 486 pertanyaan mengukur kecocokan persis Transformer murni. Anggaran evaluasi dipertahankan pada 64 posisi agar sebanding. Skor ini bukan ukuran kecerdasan umum. Panel menguji variasi pertanyaan dari materi yang sebagian besar telah dikenal.

| Kelompok | 1.12 | 2.0 |
|---|---:|---:|
| Tiga kelompok variasi dasar | 68/78 | 70/78 |
| Dialog | 19/25 | 17/25 |
| Dua pola bahasa gaul | 101/118 | 115/118 |
| Dua pola materi | 80/120 | 65/120 |
| Tindakan terminal | 55/55 | 55/55 |
| Tiga pola UltraTerminal | 69/90 | 67/90 |
| **Total** | **392/486** | **389/486** |

Percobaan pertama sebelum latihan ulang bahasa Indonesia merusak keluaran lama. Dua tahap perbaikan mengembalikan sebagian besar kecocokan. Penurunan terbesar masih terjadi pada dua pola materi. Asisten menggunakan jawaban acuan lokal jika keluaran mentah tidak cocok pada pertanyaan yang dikenali.

## Reproduksi

Gunakan Python 3.12, PyTorch 2.8 CPU dan NumPy dari direktori utama. Siapkan pasangan BPE serta bobot 1.12 di ../run2/base dari revisi dasar. Daftar [hash input](sumber2.sha256) mencantumkan lokasi berkas relatif. File 0_train_split dan 2_train_split adalah train_split.jsonl dari Slang Lexicon dan Dialogue Scenarios. Berkas aya-id.json memuat daftar pasangan inputs dan targets dari train berbahasa ind dalam urutan asli. Jalur dan rujukan sumber tersedia pada [data Indonesia](DATASET-17.md), [MASSIVE](MASSIVE.md), [UltraTerminal](ultraterminal/PETUNJUK.md) dan tautan Opus di atas. Berkas asli tidak dipublikasikan ulang. Audit sampel tambahan terpisah dari latihan.

```bash
sha256sum -c training/sumber2.sha256
python training/korpus2.py ../run2/base .. ../run2
python training/latih2.py ../run2/base ../run2
python training/selaras2.py ../run2/base ../run2 ../run2/final
python training/cakap2.py ../run2/base ../run2/final ../run2/chat
python training/uji2.py ../run2/chat ../run2/skorchat.json
```

Untuk mengemas ulang, salin weights.json dan pairs.json dari ../run2/chat ke model/ dalam salinan proyek. Kemudian jalankan:

```bash
python training/kemas_dialog.py
python training/kemas_html.py
python training/kemas_chat.py
npm test
node training/uji_konteks.cjs
```

Uji terakhir memproses 4.093 token masukan sintetis pada CPU. Uji kapasitas tersebut tidak menilai kualitas jawaban untuk dokumen panjang.
