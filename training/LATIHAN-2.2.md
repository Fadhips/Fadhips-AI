# Fadhips AI 2.2

Versi ini memakai arsitektur 2.0 dengan 5.228.400 parameter teks, 8.192 entri BPE dan 4.096 posisi. Untuk pelatihan lanjutan, bobot awal berasal dari versi 2.1. Pengujian dijalankan di CPU Cloud. Belum ada pengukuran di laptop i3-1215U.

## Data latihan

- Tahap pertama mengambil sampel dari delapan kelompok. Materi lama meliputi dialog Indonesia, bahasa gaul, istilah teknis, latihan terminal dan adaptasi Opus. Sebanyak 1.920 variasi baru memasangkan pertanyaan awal tentang istilah dengan permintaan arti atau contoh. Dua pesan pengguna dipisahkan baris baru. Jawaban sebelumnya tidak dilatih sebagai bagian dari masukan.
- Tahap kedua memperbanyak latihan contoh dan menambah 140 variasi permintaan untuk satu jawaban HTML dasar. Pada setiap langkah, 17 contoh dipilih dengan pengembalian. Jumlah variasi tersedia tidak menjamin semua variasi terpilih. Kedua tahap memakai kosakata keluaran lama saat menghitung loss.
- Data berasal dari berkas kurasi yang disertakan. Ini tidak mengulang seluruh korpus Opus atau UltraTerminal. Lihat [sumber dan lisensi 2.0](LATIHAN-2.0.md).

## Pengukuran

Panel lama menguji kecocokan teks persis dengan batas 64 posisi. Panel dua giliran menguji 70 istilah yang sudah dikenal, masing-masing untuk arti dan contoh dengan susunan pertanyaan berbeda dan batas 128 posisi. Lima prompt kode menguji kecocokan satu templat. Skor ini tidak mengukur validitas semua program atau kecerdasan umum. Panel dipakai saat memilih bobot, sehingga hasilnya bersifat perbandingan internal.

| Bobot | Lama /486 | Arti /70 | Contoh /70 | HTML /5 |
|---|---:|---:|---:|---:|
| 2.1 | 389 | 57 | 0 | 0 |
| 400 langkah | 372 | 60 | 0 | — |
| 800 langkah | 389 | 62 | 0 | 0 |
| 800 + 320 langkah | 361 | 55 | 6 | 5 |
| 2.2 gabungan | 396 | 60 | 0 | 0 |

Rilis menggunakan rata-rata berbobot per parameter dari 2.1 (35%), langkah 800 (25%) dan langkah 1.120 (40%). Tujuannya menjaga kemampuan lama. Dialog naik dari 17 ke 18 dari 25. Materi panjang turun dari 26 ke 24 dari 60, materi pendek naik dari 39 ke 43 dari 60. Latihan khusus HTML berhasil meniru satu berkas, tetapi menurunkan hasil umum dan satu uji tindakan terminal. Bobot gabungan mempertahankan 55/55 tindakan.

Untuk “coba buat kode html sederhana”, Transformer murni versi rilis masih menghasilkan definisi. Karena itu mode Asisten otomatis dan Lokal saja menggunakan templat langsung untuk kode yang didukung. Templat dapat menambahkan CSS, formulir nama, dan tombol. Chat menampilkan kode sebagai teks. Pengguna membuka hasil unduhan sendiri. Untuk istilah dan contoh, asisten dapat mengambil jawaban acuan jika hasil mentah tidak sesuai. Hitungan berantai memakai kalkulator terpisah. Fitur ini tidak menjamin dukungan untuk semua proyek atau semua percakapan.

## Mengulang

Gunakan Python 3.12, PyTorch CPU 2.8 dan NumPy. Siapkan folder model dari commit ebf3318 (1.12, untuk tokenizer target) dan fb50315 (2.1) di luar proyek sebagai ../base112 dan ../base21. Jalankan dari akar salinan proyek.

```bash
python training/cakap22.py ../base112 ../base21 ../run22
python training/cakap22.py ../base112 ../run22/800 ../run22/code html
python training/campur22.py ../base21 ../run22/800 ../run22/code/320 ../run22/mix
python training/uji2.py ../run22/mix ../run22/panel.json
python training/uji22.py ../run22/dua.json ../base21 ../run22/400 ../run22/800 ../run22/code/320 ../run22/mix
node training/kode22.cjs ../run22/mix
npm test
python training/browser22.py demo/Fadhips.html
```

Tes browser memerlukan Playwright dan Chromium. Server statis lokal dihentikan setelah membaca berkas. Tes memeriksa unduhan, isi HTML, gaya, klik dan formulir di Chromium serta memastikan tidak ada permintaan HTTP saat percakapan. [Skor](hasil22.json) dan [log](latihan22.log).
