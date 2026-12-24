[Eksperimen Medium 3.2 dan perbandingan dengan rilis stabil](LATIHAN-3.2.md)

# Pelatihan 3.1

[Pelatihan lanjutan bahasa dan generasi mandiri](LATIHAN-3.1.md)

[Medium dan GGUF](LATIHAN-3.0.md)

[Data dan pengujian pemahaman 2.8](LATIHAN-2.8.md)

[Model kode, pengenal konteks dan pengujian](LATIHAN-2.7.md)

# Pelatihan kode 2.3

[Model kode, data dan evaluasi](LATIHAN-2.3.md)

# Latihan bahasa Indonesia 2.2

[Laporan dan cara mengulang eksperimen](LATIHAN-2.2.md)

# Latihan bahasa Indonesia 2.0

[Pelatihan, audit data dan hasil 2.0](LATIHAN-2.0.md). Gunakan bobot dasar versi yang sesuai untuk eksperimen lama.

# Latihan bahasa Indonesia 1.12

Lihat [latihan 1.12](LATIHAN-1.12.md), [panduan pelatihan dan hasil 1.11](LATIHAN-1.11.md) dan [riwayat 1.10](LATIHAN-1.10.md).

# Fadhips Diffusion v1.3

Jalankan dari direktori training dengan Python 3.12, PyTorch 2.8.0 CPU, NumPy dan Pillow. Lakukan eksperimen di salinan proyek karena langkah berikut menimpa bobot dan HTML.

```bash
python diffusion.py
python kemas_pixel.py
```

diffusion.py menghasilkan 6.000 sampel latih dan 600 sampel evaluasi dari pembuat bentuk yang sama. Variasi terbatas dan bentuk bisa berulang. Model MLP bersyarat dengan 828.800 parameter memprediksi dua kanal bersih, yaitu siluet dan tingkat warna pada kisi 32 × 32. Masukannya meliputi data yang diberi noise Gaussian, kelas dan fitur waktu. Pelatihan memakai 3.000 pembaruan AdamW, batch 64 dan jadwal noise kosinus. Log mencatat langkah, MSE batch latihan dan MSE evaluasi sebelum kuantisasi. Evaluasi mengukur rekonstruksi pada distribusi sintetis yang sama.

Bobot disimpan dengan kuantisasi int16 per tensor. diffusion.js memulai dari noise dan menjalankan DDIM deterministik 20 langkah. pixel.js memetakan kata kunci, menyusun objek dan menambahkan lanskap prosedural. Model teks tidak dilatih ulang pada rilis ini.

# Reproduksi v1.1

Tidak perlu latihan untuk menggunakan aplikasi. Aktifkan lingkungan Python 3.12 dengan PyTorch CPU 2.8.0, lalu gunakan folder training. Uji kedua versi dengan perintah berikut.

```bash
python bandingkan.py v1 ../model
```

File perbandingan.json menyimpan keluaran kedua versi. uji_bebas.txt dan uji_baru.txt memuat pasangan pertanyaan dan topik, dengan jawaban acuan dari data.txt. Pertanyaan pada ketiga set uji dikeluarkan saat membangun data latihan.

Untuk mengulang pelatihan lanjutan, kerjakan di salinan proyek karena perintah ini mengganti bobot API dan HTML. Bobot awal v1.0 tersimpan di v1/. BPE dan arsitektur tidak berubah. lanjut.py membangkitkan variasi dengan seed tetap, menggunakan 5 sampel dasar dan 13 sampel dari seluruh kumpulan per langkah. lanjut.log adalah log pelatihan v1.1.

```bash
python lanjut.py v1 --steps 1000
python bandingkan.py v1 ../model
python kemas_html.py
```

## Pelatihan dasar v1.0

Gunakan terminal di folder training. Latihan bersifat opsional. API dan demo sudah dilengkapi bobot siap pakai. Lingkungan rujukan menggunakan Python 3.12 dan PyTorch CPU 2.8.0.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pillow
python fadhips.py latih --langkah 2000
python fadhips.py uji
python fadhips.py chat
```

Perintah latih membuat ulang mini.pt dan mini.resume dari bobot acak. Untuk melanjutkan latihan pada data yang sama, gunakan `python fadhips.py latih --lanjut --langkah 50`. Jangan menyalin pertanyaan dari uji.txt ke data.txt. Berkas `angka.txt` hanya digunakan bila opsi `--angka` dipilih.

- [Log pelatihan](latihan.log) mencatat loss per batch. [Hasil PyTorch](hasil.log) memuat kesalahan pada set uji.
- [Uji bebas](uji_bebas.txt) mencantumkan pertanyaan dan topik. [Hasil demo](hasil_bebas.json) berisi pertanyaan, keluaran Transformer, jawaban Asisten, acuan, dan penanda apakah pertanyaan muncul persis dalam latihan.
- `python latih_topik.py` membuat model/topik.json dan model/materi.json untuk pengenal 144 topik. `python latih_media.py` membuat media.json untuk tiga pengklasifikasi media. Keduanya memakai data sintetis.
- Pelatihan dasar dengan fadhips.py membuat keluaran di folder ini. API tetap membaca model/ dan demo tetap menggunakan bobot yang tertanam di HTML. Hasil dapat bervariasi menurut versi pustaka dan perangkat.

## Generator gambar v1.2

Di folder training, jalankan `python latih_gambar.py` untuk melatih ulang dan menimpa model/pixel.json. Jalankan `python kemas_pixel.py` untuk menanamkan bobot, pixel.js dan studio.js ke HTML. Lakukan eksperimen di salinan proyek.

Decoder berisi 586.512 parameter. Masukan mencakup delapan kelas objek dan dua nilai acak. Dua lapisan tersembunyi dengan aktivasi ReLU memprediksi tujuh label palet untuk setiap piksel sprite 32 × 32. Pelatihan memakai AdamW dan cross entropy selama 20 epoch pada 3.200 contoh sintetis dari pembuat bentuk di latih_gambar.py. Bobot dikemas dengan kuantisasi int8 per tensor.

Pada 400 contoh tambahan dari generator sintetis yang sama, kecocokan piksel objek setelah kuantisasi sekitar 99,3%. Motif dasar berulang. Pengujian ini mengukur kemampuan meniru pola pembuat bentuk, bukan pemahaman bebas atas gambar atau teks. Komposisi latar, pemetaan warna dan pembacaan kata kunci dilakukan oleh pixel.js.

## Asisten lokal 1.5

Jalankan dari direktori utama proyek.

```bash
python training/latih_topik.py
python training/kemas_chat.py
node training/uji_chat.cjs
node --test test.js
```

Skrip pertama melatih pengenal topik dari bobot acak dengan PyTorch CPU menggunakan data.txt dan 60 entri materi.txt. Setiap baris materi berisi topik, penjelasan dan contoh dipisahkan tanda |. Jaringan memakai 2.048 fitur trigram, 96 unit tersembunyi dan 144 keluaran dengan total 210.672 parameter. Pelatihan memakai 6.862 contoh berlabel termasuk variasi sintetis selama 20 epoch dengan seed 17. Skrip kedua menyelaraskan logika engine.js dan data pengenal ke HTML. Keduanya mempertahankan bobot Transformer.

Pada uji fitur terarah, versi 1.4 cocok dengan 1 dari 25 pola yang diharapkan dan versi 1.5 cocok dengan 25. Pada tiga set acuan lama, kecocokan teks Asisten lokal berubah dari 35/38, 19/20 dan 20/20 menjadi 38/38, 20/20 dan 20/20. Sebagian perubahan berupa susunan kata. Ini uji regresi internal. Untuk membandingkan dengan rilis lain, berikan lokasi engine.js rilis itu sebagai argumen uji_chat.cjs.

## Parafrasa bahasa Indonesia 1.7

Jalankan dari folder utama dengan Python 3.12, NumPy dan scikit-learn seperti pengenal MASSIVE.

```bash
python training/latih_parafrasa.py
python training/kemas_chat.py
npm test
```

Data parafrasa.txt memuat contoh lokal untuk 11 maksud serta kelas lain. Latihan memakai 1.119 variasi unik termasuk kombinasi sapaan dan partikel, dengan LinearSVC dan fitur TF-IDF dari latih_intent.py. Skrip tidak mengunduh dataset, tidak memakai riwayat pengguna dan tidak mengubah Transformer. Bobot kelas dipadatkan ke int8. Pencocokan mempertimbangkan skor, jarak ke kelas berikutnya, kata pendukung dan konteks. Salah ketik dicocokkan hanya ketika ada satu kandidat dekat di glosarium.

Pada 43 kalimat pengembangan yang sama, versi 1.6.1 cocok dengan 13 pola keluaran dan versi 1.7 cocok dengan 43. Pengujian ini mencakup aturan, normalisasi dan klasifikasi sekaligus. Contoh dipakai selama perbaikan, jadi angka tersebut tidak mewakili akurasi umum. Uji tambahan membedakan nama pengguna dan asisten, pembuat teknologi dan penolakan humor.

## UltraTerminal opsional

[Instalasi dan uji Docker](ultraterminal/PETUNJUK.md) untuk memeriksa katalog secara lokal dan menjalankan contoh terisolasi.

## Pemeriksaan panjang dataset Opus 8.7k

Unduh full_train_no_reasoning.jsonl dan full_train.jsonl dari [angrygiraffe di Hugging Face](https://huggingface.co/datasets/angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k/tree/f0330e0ca46469b3928adef18c2b55f9476d6bd3) ke folder terpisah. Pengunggah menyebut penalarannya sintetis. Keduanya merupakan variasi dari percakapan yang sama.

Dari direktori utama jalankan `python training/periksa_opus.py ../Reasoning87` dengan lokasi folder data yang sesuai. Skrip memeriksa SHA-256 dan mengukur token tanpa mengeksekusi isi data. Perhitungan memakai BPE 1.12 untuk setiap pertanyaan dan jawaban ditambah tiga token kontrol. Pesan sistem serta konteks sebelumnya tidak dihitung.

| Versi | Pasangan | Minimum | Median | Muat dalam 64 token |
|---|---:|---:|---:|---:|
| Tanpa penalaran | 14.253 | 85 | 2.265 | 0 |
| Dengan penalaran sintetis | 14.253 | 287 | 3.386 | 0 |

Pada 2.0, versi tanpa penalaran dipakai untuk kosakata, representasi token dan latihan potongan teks.
