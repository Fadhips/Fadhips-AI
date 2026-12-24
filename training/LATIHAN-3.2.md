# Fadhips Medium 3.2 · fungsi Python dan contoh pemanggilan

Checkpoint awal [3.1](https://github.com/Fadhips/Fadhips-AI/tree/4872f841ae785104ffa7ca93b4c3fd00d738bdd2) berisi 26.745.216 parameter. Satu putaran di CPU memakai seed 3201. Matriks keluaran diperbarui pada 284 baris untuk token jawaban dengan 80 iterasi optimasi margin multikelas teratur. Blok attention, embedding, ukuran konteks 8.192 dan kosakata 16.384 tidak diubah. Pengenal maksud Asisten otomatis 2.8 tetap terpisah.

## Asal contoh

| Sumber | Contoh yang masuk latihan |
|---|---:|
| Latihan ulang konsep lokal 3.1 | 1.796 |
| Latihan ulang kode lokal 3.1 | 469 |
| Latihan ulang dialog lokal 3.1 | 194 |
| Permintaan fungsi lokal | 783 |
| Variasi deskripsi tugas dalam bahasa Indonesia | 168 |
| Percakapan fungsi dan contoh pemakaian | 504 |
| MBPP sanitized train | 4 |
| CodeAlpaca train, instruksi terpilih | 3 |
| **Total** | **3.921** |

42.275 posisi jawaban dipakai. Variasi mengulang tugas yang sama dengan pilihan kata yang berbeda. Cakupan tambahan adalah penjumlahan, pengurangan, perkalian, kapitalisasi teks, pengurutan, penjumlahan isi list dan penyaringan bilangan genap.

- [Google Research, MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c), Austin dkk., 2021, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Audit 120 baris sanitized train. Pilih deskripsi 624, 629, 635, 798.
- [sahil2801, CodeAlpaca](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k/tree/152bb5e9a29651266b018106053980070a0521a1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pilih tiga instruksi penjumlahan dari 20.022 baris berdasarkan daftar yang ditinjau.
- Jawaban dan adaptasi Indonesia dibuat secara lokal. Tidak mengeksekusi kode dari dataset. Pemeriksaan mencakup SHA-256 sumber, daftar izin, pemindaian pola kredensial dan kontak, deduplikasi alfanumerik dan pengecualian panel lama. Lihat [latihan 3.1](LATIHAN-3.1.md) untuk materi latihan ulang dan [audit 2.8](LATIHAN-2.8.md) untuk sumber lama. Data mentah dan riwayat pribadi tidak disertakan.

## Cara menilai

Jalankan model mentah melalui Ollama tanpa aturan aplikasi, web, atau generator kode lain. Suhu nol, maksimal 48 token untuk panel baru. Dua kelompok memakai permintaan fungsi dan nama atau deskripsi tugas. Kelompok ketiga memberi model pertanyaan pertama, menyisipkan jawaban model sendiri dalam konteks, lalu meminta contoh penggunaan. Nilai satu hanya jika fungsi dan pemanggilan benar. Uji ini mengukur variasi bahasa untuk tugas yang telah dilatih, bukan kemampuan menyelesaikan algoritma baru. Kerangka pertanyaan disiapkan sebelum pelatihan. Pilihan acak dan skor panel baru tidak digunakan untuk menyetel kandidat.

Fungsi harus sesuai dengan salah satu struktur AST Python yang diizinkan. Hanya kode yang lolos pemeriksaan ini dijalankan di proses Python terisolasi dengan opsi -IS, direktori sementara, lingkungan kosong dan batas waktu. Dua masukan diuji per fungsi, termasuk bilangan negatif, nol atau koleksi kosong. Implementasi alternatif yang sah dapat gagal karena pemeriksaan ketat ini. Tidak ada eksekusi kode otomatis dari pengguna di Medium.

## Keputusan

Cabang eksperimen khusus kode. **Tetap gunakan 3.1 di main untuk bahasa umum.** Kemampuan Python meningkat, tetapi model lebih sering salah saat menjawab pertanyaan umum. Cross-entropy diagnostik pada 630 posisi yang sama dengan versi 3.1 naik dari 1,9968 menjadi 3,8637. Nilai lebih rendah lebih baik. Hasil ini tidak mendukung penggantian model utama.

| Kelompok | 3.1 | Kandidat |
|---|---:|---:|
| Fungsi disebut dengan nama | 2/14 | 11/14 |
| Hanya deskripsi fungsi | 1/7 | 2/7 |
| Fungsi lalu contoh pemanggilan | 0/7 | 7/7 |
| Total panel baru | 3/28 | 20/28 |
| eval31 | 27/29 | 25/29 |
| holdout31 | 8/18 | 8/18 |

Tujuh uji dua giliran memakai pertanyaan pembuka yang sudah dikenal, kemudian permintaan lanjutan baru. Setiap contoh berbeda dari prompt latihan lengkap setelah normalisasi. Variasi semakna masih dapat sangat mirip. Uji ini tidak mengukur memori percakapan panjang. Model masih keliru memilih operasi ketika diminta mengurangi dan mengalikan tanpa nama fungsi. Pertanyaan tentang pengertian Python dan chatbot yang dijawab benar oleh 3.1 sekarang keliru. Langkah berikutnya adalah melindungi prediksi bahasa lama dengan regularisasi terhadap distribusi keluaran lama dan menambah ragam uraian fungsi.

Seluruh pengujian npm lulus. Pengujian browser memeriksa Medium dan Lokal. API lokal menjawab “buat fungsi kali python” dengan definisi yang benar dan “contohnya” dengan print(kali(6, 3)). Untuk tindak lanjut pendek tentang pemakaian fungsi, aplikasi dapat menyertakan satu pertukaran Medium sebelumnya. Jalur ini hanya menyusun konteks, tidak memilih jawaban atau menjalankan kode.

## Reproduksi

Gunakan Python 3.12, dependensi training/requirements30.txt, PyArrow dan Ollama. Siapkan direktori sementara kosong di luar repositori. Jalankan dari direktori utama. Unduh [berkas train MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/sanitized/train-00000-of-00001.parquet) sebagai mb.parquet di direktori sementara dan [CodeAlpaca](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k/resolve/152bb5e9a29651266b018106053980070a0521a1/code_alpaca_20k.json) sebagai code.json.

```bash
export D=/jalur/ke/direktori-sementara
export FADHIPS_SEED=3201
git show 4872f841ae785104ffa7ca93b4c3fd00d738bdd2:model/fadhips-27m.gguf > "$D/base.gguf"
cp model/vocab30.model "$D/vocab.model"
python training/audit32.py "$D" "$D/code.json"
PYTHONPATH=training python -c 'import panel32,json; print(json.dumps(list(panel32.panel(1983275631))),end="")' > "$D/panel.json"
sed '1cFROM ./base.gguf' Modelfile > "$D/Modelfile"
ollama create fadhips-medium:3.1 -f "$D/Modelfile"
python training/panel32.py fadhips-medium:3.1 "$D/panel.json" > "$D/pre"
python training/latih32.py "$D"
python training/export30.py "$D" "$D/new.gguf" 3.2
sed '1cFROM ./new.gguf' Modelfile > "$D/Modelfile"
ollama create fadhips-medium:3.2 -f "$D/Modelfile"
python training/panel32.py fadhips-medium:3.2 "$D/panel.json" > "$D/post"
python training/verify32.py "$D"
for model in fadhips-medium:3.1 fadhips-medium:3.2; do
  python training/eval31.py "$model"
  python training/holdout31.py "$model"
done
npm test
```

Gunakan `python training/valid30.py LAMA/aya-id.json "$D/base.gguf"` dan ulangi dengan new.gguf untuk loss. Lihat [laporan 3.0](LATIHAN-3.0.md) untuk data evaluasi. Panel baru dikunci sebelum pelatihan, seed 1983275631 dan SHA-256 fbbca359f82da4f670229171505599dcc360c18c95ab62d39961ad0fa1773eac. SHA-256 GGUF kandidat d80a07952caf4fff1e931d128e6818b2b7b0834c2369af7ac53380f0f847e6e4.
