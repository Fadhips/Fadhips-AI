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
- `python latih_topik.py` membuat topik.json untuk pengenal 84 topik. `python latih_media.py` membuat media.json untuk tiga pengklasifikasi media. Keduanya memakai data sintetis.
- Pelatihan dasar dengan fadhips.py membuat keluaran di folder ini. API tetap membaca model/ dan demo tetap menggunakan bobot yang tertanam di HTML. Hasil dapat bervariasi menurut versi pustaka dan perangkat.

## Generator gambar v1.2

Di folder training, jalankan `python latih_gambar.py` untuk melatih ulang dan menimpa model/pixel.json. Jalankan `python kemas_pixel.py` untuk menanamkan bobot, pixel.js dan studio.js ke HTML. Lakukan eksperimen di salinan proyek.

Decoder berisi 586.512 parameter. Masukan mencakup delapan kelas objek dan dua nilai acak. Dua lapisan tersembunyi dengan aktivasi ReLU memprediksi tujuh label palet untuk setiap piksel sprite 32 × 32. Pelatihan memakai AdamW dan cross entropy selama 20 epoch pada 3.200 contoh sintetis dari pembuat bentuk di latih_gambar.py. Bobot dikemas dengan kuantisasi int8 per tensor.

Pada 400 contoh tambahan dari generator sintetis yang sama, kecocokan piksel objek setelah kuantisasi sekitar 99,3%. Motif dasar berulang. Pengujian ini mengukur kemampuan meniru pola pembuat bentuk, bukan pemahaman bebas atas gambar atau teks. Komposisi latar, pemetaan warna dan pembacaan kata kunci dilakukan oleh pixel.js.
