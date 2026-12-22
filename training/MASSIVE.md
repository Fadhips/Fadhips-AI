# Pengenal maksud Fadhips AI 1.6

Fadhips memakai [MASSIVE 1.1 dari Amazon Science](https://huggingface.co/datasets/AmazonScience/massive), Jack FitzGerald dkk., *MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages* ([makalah](https://arxiv.org/abs/2204.08582)). Lisensi data [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MASSIVE dilokalkan dari SLURP. Amazon tidak mensponsori proyek ini.

Versi sumber mengacu pada [pemuatan resmi dataset](https://huggingface.co/datasets/AmazonScience/massive/blob/ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740/massive.py). Skrip Fadhips mengunduh arsip 1.1 Amazon, memeriksa SHA-256 dan membaca hanya 1.1/data/id-ID.jsonl. Tidak ada kode dari Hub yang dieksekusi. Data mentah dan identitas anotator tidak disertakan dalam distribusi. Paket untuk pengguna akhir sudah berisi bobot dan dapat dijalankan offline.

## Metode

Kolom utt dan intent dari partisi train digunakan untuk melatih LinearSVC dari nol. Fitur mencakup kata, pasangan kata dan potongan tiga atau empat karakter yang dipetakan ke 16.384 indeks. Model memakai TF-IDF biner, normalisasi L2, C=3 dan seed 17. Koefisien 60 kelas dikuantisasi ke int8 dengan skala per kelas. Perubahan ini dan pemilihan bahasa merupakan adaptasi oleh Fadhips. Tidak ada jawaban percakapan yang disalin dari dataset.

| Partisi | Jumlah | Label benar setelah kuantisasi |
|---|---:|---:|
| Latih | 11.514 | — |
| Validasi | 2.033 | 1.715 |
| Uji | 2.974 | 2.501 (84,1%) |
| Bagian uji dengan teks yang tidak identik dengan data latih | 2.767 | 2.301 (83,2%) |

Pemeriksaan duplikat mengabaikan kapitalisasi dan spasi di ujung teks. Versi JavaScript mencapai jumlah label benar yang sama di set uji resmi. Skor ini mengukur klasifikasi satu maksud dari 60 pilihan pada data MASSIVE. Kemampuan menjawab chat bebas, mengingat konteks dan memilih respons akhir memerlukan pengujian terpisah.

Setelah aturan lama dan glosarium, engine.js memeriksa perintah lokal dan memakai hasil pengenal untuk sejumlah fitur. Pemeriksaan kata pendukung dan jarak skor mengurangi jawaban yang salah topik. Model tidak terhubung ke perangkat pintar, alarm, layanan transaksi, cuaca atau berita langsung. Label yang belum didukung dapat menghasilkan permintaan klarifikasi. Waktu menggunakan jam mesin yang menjalankan inferensi. Daftar sementara tidak cocok untuk pengingat penting.

## Reproduksi

Lingkungan uji memakai Python 3.12, numpy 2.3.5, scikit-learn 1.8.0 dan Node.js. Tidak perlu menambah dependensi pada server pengguna.

```bash
python training/latih_intent.py
python training/kemas_chat.py
npm test
```

Jika sudah menyimpan id-ID.jsonl resmi, berikan jalurnya sebagai argumen skrip Python. Gunakan `node training/uji_intent.cjs /lokasi/id-ID.jsonl` untuk menghitung ulang hasil pada implementasi JavaScript. Jalankan tes tanpa argumen untuk menguji dialog lokal saja.

## Pemilihan sumber

Dua alternatif yang ditinjau adalah [INTISARI v5](https://huggingface.co/datasets/INTISARI/intisari-indonesian-chat-v5) dan [tegar1kemang/indonesian-chat](https://huggingface.co/datasets/tegar1kemang/indonesian-chat). Sampel pertama memuat percakapan berulang, identitas asisten lain dan respons yang tidak cocok dengan pertanyaan. Sampel kedua berisi 200 percakapan dan beberapa rekomendasi lokal yang mudah berubah. Kedua dataset tersebut tidak digunakan dalam pelatihan ini.
