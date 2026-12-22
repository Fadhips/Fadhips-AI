# Dataset untuk percakapan Indonesia

Pemeriksaan dilakukan terhadap berkas asli di Hugging Face. Sejak 1.10, sebagian materi dari ketiga sumber ini telah diadaptasi untuk [latihan lanjutan](LATIHAN-1.10.md). Label lisensi berasal dari kartu dataset. Periksa juga asal data sebelum melakukan distribusi ulang.

| Prioritas dan rujukan | Temuan | Penggunaan yang disarankan |
|---|---|---|
| 1. [Indonesian Slang Lexicon](https://huggingface.co/datasets/LorthGyu/indonesian-slang-lexicon/tree/7f261badaeb72ed5d5de251d4f86e6ca0bd53771) · MIT | 520 istilah berbeda, termasuk hallo → halo dan gmn → bagaimana. Ada 433 contoh dengan pola “dipakai anak muda” yang berulang. | Kurasi pasangan kata untuk pengenalan variasi ejaan. Hindari penggantian global pada nama, kode dan singkatan ambigu. |
| 2. [Indonesian Dialogue Scenarios](https://huggingface.co/datasets/LorthGyu/indonesian-dialogue-scenarios/tree/e045d724f4ebd9703f729e443e0d9d998f035fdb) · MIT | 150 dialog berbeda dalam 10 situasi, termasuk sekolah, pasar dan kantor. | Uji rujukan dan pergantian topik dalam percakapan. Ini dialog antarmanusia sehingga pembicara perlu dipetakan ulang sebelum latihan asisten. |
| 3. [Aya Dataset](https://huggingface.co/datasets/CohereForAI/aya_dataset/tree/f9ea04583f02a8f86404ff6c58bf75fe637df8a2) · Apache-2.0 | 786 baris bahasa Indonesia di partisi train. Sampel mencakup perbandingan, analisis sentimen dan pertanyaan berdasarkan teks. | Kurasi instruksi dan jawaban pendek untuk eksperimen model bahasa. Pisahkan soal yang perlu dokumen panjang, data sensitif dan fakta yang cepat berubah. |

Untuk dua sumber pertama, hitung train.jsonl sekali. Berkas train_split dan val merupakan pembagian data yang sama. Untuk Aya, periksa kolom language_code = 'ind' pada train-00000-of-00001.parquet. DuckDB 1.4.3 dipasang sementara di Cloud untuk inspeksi Parquet. Aplikasi tidak memerlukan DuckDB atau unduhan dataset.
