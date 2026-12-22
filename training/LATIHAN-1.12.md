# Fadhips AI 1.12 · konsep teknis dan tindakan terminal

Model 1.558.960 parameter dilatih lanjut pada CPU dari [versi 1.11](https://github.com/Fadhips/Fadhips-AI/tree/21d37851cbdd3fdfb49ca2c7432542bc28786fa8). Arsitektur tetap lima lapisan, konteks 64 token.

- Tahap pertama menggunakan 800 langkah dengan 3.840 variasi dari 30 konsep. [ultra112.txt](ultra112.txt) mencantumkan ID tugas sumber, istilah dan jawaban. Materi diadaptasi manual dalam bahasa Indonesia dari 19 deskripsi tugas pada [UltraTerminal oleh harness-hub](https://huggingface.co/datasets/harness-hub/UltraTerminal/tree/bcf9795872190c41f407e20f54dbb053e0b2c298), bagian hard, train, training_admissible=true, [Apache 2.0](lisensi/Apache-2.0.txt). Skrip memeriksa checksum katalog serta metadata setiap tugas.
- Tahap kedua menggunakan 500 langkah dan 2.420 variasi instruksi lokal untuk sembilan tindakan dari [aksi112.txt](aksi112.txt). Kedua tahap mengambil sampel acak termasuk materi lama. Jumlah variasi menyatakan ukuran kumpulan, bukan jumlah contoh unik yang pasti terambil.
- Latihan terawasi memprediksi token jawaban atau perintah. Fadhips belum dilatih dengan reinforcement learning atau dinilai sebagai pemecah seluruh tugas asli UltraTerminal. [Log](latihan112.log).

## Kecocokan persis jawaban mentah

| Uji tanpa alat dan glosarium | 1.11 | 1.12 |
|---|---:|---:|
| Materi lama | 273/341 | 268/341 |
| Topik UltraTerminal dalam tiga pola | 0/90 | 69/90 |
| Prediksi perintah dari 55 variasi | 0/55 | 55/55 |

Prompt uji tidak ada di kumpulan latihan yang diperiksa. Jawaban dan konsep sudah dikenal. Pola “bisa jelasin … sebentar” hanya mencapai 12/30. Penurunan pada soal lama mencakup dialog dan bahasa gaul. Lihat [hasil lengkap](hasil112.json). Prediksi perintah dinilai terpisah dari eksekusi program.

## Reproduksi

Siapkan katalog [UltraTerminal](ultraterminal/PETUNJUK.md), Python 3.12 dengan PyTorch CPU 2.8 dan model/weights.json serta model/pairs.json dari versi 1.11 di ../awal111. Dari folder utama jalankan:

```bash
python training/latih112.py ../awal111 training/ultraterminal/data/hard.jsonl ../run112
python training/aksi112.py ../run112 ../aksi112
python training/eval112.py ../awal111 ../sebelum.json
python training/eval112.py ../aksi112 ../sesudah.json
```

Untuk memperbarui aplikasi pada salinan proyek, salin weights.json dari ../aksi112 ke model/ lalu jalankan:

```bash
python training/kemas_dialog.py
python training/kemas_html.py
python training/kemas_chat.py
npm test
```
