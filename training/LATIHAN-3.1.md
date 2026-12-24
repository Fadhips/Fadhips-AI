# Fadhips Medium 3.1

Pelatihan melanjutkan [bobot 3.0](https://github.com/Fadhips/Fadhips-AI/tree/0bc96b979eb71bf57f0a88ab63c10f70c66b8604) pada CPU. Arsitektur, kosakata dan ukuran konteks tetap sama. Keluaran dua panel model berasal dari GGUF melalui Ollama dengan suhu nol dan batas 40 token, tanpa kalkulator, kamus, pencarian web, aturan Asisten otomatis atau pemanggilan model kode.

## Materi dan metode

Sumbernya adalah contoh lokal dari data.txt, pola pertanyaan bahasa Indonesia dan contoh kode pendek yang ditulis untuk pelatihan ini. Tidak memakai riwayat pribadi. Pertanyaan dari panel pengembangan dikeluarkan dari latihan baru setelah normalisasi huruf dan tanda baca. Topik dan jawaban yang sama dapat muncul pada latihan serta pengujian. Panel mengukur ketahanan terhadap variasi bahasa pada materi yang sudah dikenal. Validasi berbasis hash mengikuti pemisahan 3.0.

1. Latih ulang proyeksi keluaran dengan 1.418 contoh unik, termasuk 1.078 permintaan definisi, 284 permintaan kode dan 56 pesan percakapan. Simpan representasi internal supaya tahap ini bisa diulang tanpa menghitung ulang seluruh model.
2. Perluas kumpulan menjadi 2.487 contoh unik, termasuk 1.796 definisi, 497 permintaan kode dan 194 pesan percakapan. Angka ini mencakup banyak contoh tahap pertama. Latih matriks query dan key pada lapisan terakhir selama empat epoch dengan AdamW pada posisi awal jawaban dan posisi lanjutan acak. Bekukan tujuh lapisan pertama. Hitung ulang proyeksi keluaran untuk 238 token jawaban menggunakan 22.420 posisi target. Tahap terakhir ini memakai bobot proyeksi 3.0 sebagai titik awal dan hasil pelatihan perhatian terbaru.
3. Uji keluaran lengkap sampai token akhir. Keberhasilan memerlukan kecocokan pola jawaban dan keluaran tidak terpotong. Pola dapat menerima jawaban yang masih kurang tepat. Periksa transkrip saat mengulangi evaluasi.

## Hasil

| Panel | 3.0 | 3.1 |
|---|---:|---:|
| Pengembangan, konsep | 1/16 | 14/16 |
| Percakapan singkat | 0/4 | 4/4 |
| Kode sederhana | 0/4 | 4/4 |
| Kontrol lama | 5/5 | 5/5 |
| Total pengembangan | 6/29 | 27/29 |
| Panel terpisah, GGUF langsung | 0/18 | 8/18 |

Panel pengembangan terlihat selama penyetelan. Kandidat proyeksi pertama mencapai 17/29. Kandidat dengan perhatian baru dan sebagian posisi keluaran mencapai 21/29, termasuk satu regresi perkenalan. Kandidat akhir melatih proyeksi pada seluruh posisi jawaban selama 95 iterasi. Hasilnya 27/29 dengan kelima kontrol tetap benar. Model masih keliru menjelaskan loop dan fungsi. Cross-entropy blok diagnostik 630 target dari versi 3.0 berubah dari 2,9524 ke 1,9968. Topik dan teks jawaban berulang, jadi nilai ini tidak mewakili akurasi dunia nyata.

Panel terpisah berisi 18 pertanyaan tanpa kecocokan tepat setelah normalisasi pada data baru. GGUF 3.1 menjawab 1/10 definisi, 3/4 percakapan dan 4/4 contoh kode dengan benar. Setelah melihat perbedaan kapitalisasi, kami menambahkan normalisasi masukan di API. Pada panel yang sama melalui API lokal, hasil menjadi 14/18 termasuk 7/10 definisi. Pengujian API memakai batas 80 token dan pemeriksaan pola. Hasil ini sudah dipengaruhi penyesuaian pada panel. GPU, database, AI dan sapaan informal masih bermasalah. Normalisasi tidak mengisi jawaban. Masukan dengan kutipan, simbol kode atau penanda perintah kode tertentu dipertahankan.

Coba “menurutmu apa itu ram” atau “buat kode python halo”. Mode Medium menjawab dari bobot, hanya memakai pesan terbaru dan dapat mengulang atau mencampur konsep. Untuk tugas berantai pilih Asisten otomatis. Keluaran kode diuji dengan pola teks. Periksa sebelum menjalankannya.

## Reproduksi

Gunakan Python 3.12, [dependensi pelatihan](requirements30.txt), Ollama lokal dan direktori kerja kosong. Jalankan dari direktori utama pada salinan kerja. Gunakan nama model uji yang berbeda dari nama produksi jika melakukan eksperimen. Berkas sementara besar tidak ikut rilis.

```bash
mkdir -p kandidat
git show 0bc96b979eb71bf57f0a88ab63c10f70c66b8604:model/fadhips-27m.gguf > kandidat/base.gguf
cp model/vocab30.model kandidat/vocab.model
python training/bahasa31.py kandidat kandidat/base.gguf
python training/fit31.py kandidat kandidat/base.gguf
python training/export30.py kandidat kandidat/linear.gguf 3.1
python training/attention31.py kandidat
python training/fit31.py kandidat kandidat/base.gguf .3 full
python training/export30.py kandidat kandidat/new3.gguf 3.1
```

Untuk menguji rilis, jalankan perintah ini setelah mengimpor 3.0 dari versi sebelumnya. Gunakan folder terpisah jika perlu. Jalankan perintah untuk model 3.1 dari direktori rilis ini.

```bash
ollama create fadhips-medium:3.1 -f Modelfile
python training/eval31.py fadhips-medium:3.0
python training/eval31.py fadhips-medium:3.1
python training/holdout31.py fadhips-medium:3.0
python training/holdout31.py fadhips-medium:3.1
npm test
```

Untuk uji API, jalankan server 3.1 lalu gunakan `python training/api31.py 8787 ~/.config/fadhips-ai/api.key` di komputer yang sama. Ubah nomor port dan lokasi kunci sesuai konfigurasi. Jangan unggah kunci.
