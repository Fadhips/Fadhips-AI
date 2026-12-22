# Fadhips AI 1.11 · lima lapisan

Model bahasa Fadhips tumbuh dari 1.057.552 menjadi 1.558.960 parameter terlatih. Dua blok baru menyalin lapisan lama dengan proyeksi keluaran awal bernilai nol agar jalur residual mempertahankan hasil awal. Lebar 144, empat kepala attention, tokenizer BPE dan konteks 64 token tetap sama. Kedua tahap melatih seluruh bobot menggunakan CPU. Model foto terpisah.

## Data

Bobot awal diambil dari [Fadhips 1.10](https://github.com/Fadhips/Fadhips-AI/tree/768b569803589bdc2d733bc501ff891a12de995b). Lihat [sumber dan lisensi sebelumnya](LATIHAN-1.10.md). Tahap pertama memakai 1.500 langkah dengan 4.457 variasi dari 59 topik materi lokal yang muat dalam batas token. Tahap berikutnya memakai 800 langkah dengan kumpulan 8.204 variasi posisi istilah dan panjang kalimat. Keduanya juga mengambil sampel dari data lama. Kumpulan bisa tumpang tindih. Angka ini menghitung contoh yang tersedia untuk pengambilan sampel acak. Pencarian internet selama chat tidak memperbarui model.

## Uji internal

Kecocokan persis jawaban Transformer murni. Semua prompt uji diperiksa terhadap kumpulan latihan yang dibangkitkan. Topik dan jawaban acuan sudah dikenal. Dua pola pertanyaan tambahan masing-masing mencakup 60 entri materi. Kinerja pada pola panjang tahap pertama memotivasi pelatihan tahap kedua, sehingga ini merupakan evaluasi pengembangan.

| Kelompok | 1.10 | 1.11 |
|---|---:|---:|
| Variasi awal | 37/38 | 36/38 |
| Pertanyaan bebas | 17/20 | 19/20 |
| Topik lama dengan susunan baru | 16/20 | 16/20 |
| Dialog | 20/25 | 21/25 |
| Bahasa gaul A | 50/59 | 59/59 |
| Bahasa gaul B | 35/59 | 48/59 |
| Materi, pola panjang | 0/60 | 33/60 |
| Materi, pola pendek | 0/60 | 41/60 |
| **Total** | **175/341** | **273/341** |

Satu kelompok menurun. Model masih bisa keliru, terutama pada kalimat panjang. Skor ini tidak mengukur akurasi umum atau kualitas hasil pencarian. Asisten otomatis memakai acuan dan aturan tambahan untuk memilih jawaban lokal atau pencarian. Lihat [hasil lengkap](hasil111.json) dan [log pelatihan](latihan111.log).

## Reproduksi dengan Python 3.12 dan PyTorch CPU 2.8

Salin weights.json dan pairs.json dari folder model versi 1.10 ke ../awal110. Jalankan dari direktori utama.

```bash
python training/latih111.py ../awal110 ../run111
python training/variasi111.py ../run111/1500 ../run111/final
python training/eval111.py ../awal110 ../sebelum.json
python training/eval111.py ../run111/final ../sesudah.json
```

Untuk mengemas bobot baru, salin weights.json dari keluaran final ke model/ pada salinan proyek, lalu jalankan kedua skrip berikut.

```bash
python training/kemas_html.py
python training/kemas_chat.py
npm test
```
