# Fadhips AI 1.10 · latihan lanjutan bahasa Indonesia

Parameter Transformer tetap 1.057.552, dengan konteks 64 token. Bobot awal berasal dari [versi 1.9](https://github.com/Fadhips/Fadhips-AI/tree/3f80c0f735ecfcbca14a1e5637c1d6dbd4f8035c) yang dikembangkan dari bobot acak Fadhips. Pelatihan ini tidak memuat model bahasa pihak ketiga. Bobot SD-Turbo untuk foto tidak berubah.

## Materi yang digunakan

Data dipilih manual dari sumber yang ditinjau dalam [catatan dataset](DATASET-17.md). Pengecekan awal memakai DuckDB 1.4.3 di Cloud. Sumber mentah, ID pekerja dan percakapan pribadi pengguna tidak dibundel.

| Sumber | Seleksi dan perubahan |
|---|---|
| [Indonesian Slang Lexicon](https://huggingface.co/datasets/LorthGyu/indonesian-slang-lexicon/tree/7f261badaeb72ed5d5de251d4f86e6ca0bd53771) | 59 dari 468 istilah train_split. Arti diringkas dan diperiksa. Lihat gaul20.txt. |
| [Indonesian Dialogue Scenarios](https://huggingface.co/datasets/LorthGyu/indonesian-dialogue-scenarios/tree/e045d724f4ebd9703f729e443e0d9d998f035fdb) | 9 dari 135 dialog train_split dipakai sebagai dasar situasi. Sapaan dan peran diubah untuk asisten. Tag D di chat20.txt mengacu ke ID asli. |
| [Aya Dataset](https://huggingface.co/datasets/CohereForAI/aya_dataset/tree/f9ea04583f02a8f86404ff6c58bf75fe637df8a2) | 9 dari 786 instruksi train bahasa Indonesia. Teks dipersingkat, diterjemahkan ke bentuk chat dan dikoreksi. Tag A adalah indeks mulai nol setelah filter language_code = ind dalam urutan berkas. |
| Fadhips | 15 kelompok tambahan bertanda L serta variasi singkatan dari materi lama. |

Kedua dataset LorthGyu tercantum sebagai [MIT](lisensi/MIT-LorthGyu.txt). Aya oleh Cohere For AI dan kontributor (Singh dkk., 2024) memakai [Apache 2.0](lisensi/Apache-2.0.txt). Semua materi berlabel D dan A adalah adaptasi. Pemilihan ini tidak mewakili semua topik dataset.

## Reproduksi

Dari direktori utama, gunakan Python 3.12 dan PyTorch CPU 2.8.0. Salin weights.json dan pairs.json dari direktori model versi 1.9 ke direktori terpisah. Perintah berikut mengasumsikan nama direktori ../awal19 dan menyimpan hasil di ../latihan. Pengecekan SHA-256 mencegah pelatihan tak sengaja dari bobot versi lain.

```bash
python training/latih_chat20.py ../awal19 ../latihan
python training/variasi20.py ../latihan/1200 ../latihan/final
python training/uji_bobot20.py ../awal19 ../sebelum.json
python training/uji_bobot20.py ../latihan/final ../sesudah.json
```

Gunakan bobot final/weights.json sebagai model/weights.json di salinan proyek untuk membuat ulang demo. Jalankan python training/kemas_dialog.py, python training/kemas_html.py dan python training/kemas_chat.py lalu npm test. Latihan dan pengujian tidak memerlukan unduhan dataset karena materi kurasi disertakan. Tokenizer BPE tetap sama.

Putaran pertama memakai AdamW, laju belajar kosinus 0,00032 hingga 0,00002, clipping gradien 1, seed Torch 220 dan seed sampling 219. Dari 16 baris per langkah, 2 diambil dari data dasar, 4 dari seluruh data lama, 6 dari dialog, 3 dari istilah dan 1 dari variasi topik. Ada 1.200 langkah dan 19.200 pengambilan sampel dengan pengulangan. Kumpulan lama berisi 9.492 contoh. Tambahan terdiri dari 2.068 variasi dialog, 590 pertanyaan istilah dan 1.008 variasi topik. Jumlah gabungan 13.158 entri dengan 13.150 pertanyaan unik. Data sintetis memiliki banyak jawaban yang berulang.

Putaran kedua menambah 12.629 variasi dari istilah, topik dan dialog yang sama, termasuk cara bertanya yang lebih santai. AdamW berjalan 800 langkah dengan batch 16, laju belajar kosinus 0,00016 hingga 0,000015, seed Torch 191 dan seed sampling 192. Rincian komposisi ada di variasi20.py. Total kedua putaran adalah 2.000 langkah, 32.000 pengambilan sampel dan 25.554 pertanyaan unik yang tersedia dari 25.787 entri. Tidak semua entri harus terpilih dalam sampling acak. Log menampilkan rata-rata loss latihan per 100 langkah, bukan skor akhir.

## Pengujian

Pengujian memakai keluaran persis Transformer murni, tanpa database, aturan, klasifikasi atau pencarian. Skrip memeriksa pertanyaan uji tidak ada dalam data pelatihan pada tingkat token. Topik dan jawaban sudah dikenal. Uji gaul memakai pola kalimat baru yang sama untuk 59 istilah. Uji ini mengukur penguasaan materi terbatas dan tidak menunjukkan akurasi chat umum. Mode Asisten memeriksa jawaban terhadap materi kurasi untuk pertanyaan yang dikenali dan memakai acuan bila berbeda. Sumber respons terlihat di chat.

| Kumpulan soal | v1.9 | v1.10 |
|---|---:|---:|
| Variasi lama | 35/38 | 37/38 |
| Kalimat bebas awal | 17/20 | 17/20 |
| Kalimat bebas tambahan | 11/20 | 16/20 |
| Dialog | 2/25 | 20/25 |
| “Kak apa arti … sih” | 0/59 | 50/59 |
| “Permisi … itu maksudnya apa ya” | 0/59 | 35/59 |

Pada akhir putaran pertama, dialog mencapai 17/25 dan pola gaul pertama hanya 2/59. Hasil tersebut memandu pembuatan variasi di putaran kedua. Pola kedua disisihkan pada putaran kedua. Tidak ada pertanyaan uji yang identik dengan pertanyaan latihan. Beberapa jawaban murni masih meleset, misalnya “hallo juga kak” dijawab “Sama-sama!”. Lihat [hasil tiap soal](hasil20.json) dan [log pelatihan](latihan20.log).

Untuk memeriksa model yang benar-benar dikirim ke klien, jalankan `node training/verifikasi20.cjs`. Pengujian membandingkan teks keluaran mesin JavaScript dengan hasil Python untuk setiap pertanyaan.
