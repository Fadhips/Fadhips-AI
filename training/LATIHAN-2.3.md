# Fadhips AI 2.3 · Model kode

Fadhips kini memiliki dua jaringan untuk teks dan kode dengan total 5.387.587 parameter. Transformer bahasa 2.2 tetap memiliki 5.228.400 parameter. Model kode baru memiliki 159.187 parameter. Angka ini tidak menyertakan klasifikasi maksud atau model media. Satu permintaan tidak selalu memakai kedua jaringan.

## Cara menghasilkan kode

Asisten memakai aturan bahasa Indonesia untuk mengubah permintaan menjadi fitur seperti bahasa, operasi, batas perulangan, warna dan jenis kontrol. Untuk beberapa perubahan, asisten juga membaca jawaban terakhir. Model kode menerima fitur tersebut dan 16 token kode sebelumnya. Tiap token punya vektor 16 angka. Dua lapisan berukuran 256 dan 192 dengan aktivasi ReLU memprediksi token berikutnya. Dekoder memilih token dengan skor tertinggi sampai tanda akhir atau batas 384 langkah. Model berjalan di JavaScript pada CPU. Tidak ada unduhan bobot tambahan atau eksekusi kode otomatis.

Contoh latihan disusun dengan pola di [kode23.py](kode23.py). Model belajar mengulang dan menggabungkan pola terbatas. Jalur Model kode menyusun teks token demi token dari bobot. Pemahaman permintaan, pemeriksaan batas angka dan rujukan ke jawaban sebelumnya masih memakai aturan. Transformernya sendiri tidak mendapat latihan baru di rilis ini. Mode Transformer murni bisa tetap menjawab dengan definisi. Beberapa pelajaran di luar model kode masih memakai acuan lokal.

## Sumber dan evaluasi

[Opus sintetis oleh angrygiraffe](https://huggingface.co/datasets/angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k/tree/f0330e0ca46469b3928adef18c2b55f9476d6bd3) menggunakan [Apache 2.0](lisensi/Apache-2.0.txt). Skrip memeriksa SHA-256 dari full_train_no_reasoning.jsonl, memilih 359 potongan kode pendek dengan filter bahasa, karakter dan isi, serta memeriksa sintaks Python. Tidak ada eksekusi potongan dari internet. Sebagian token di luar kosakata tidak dijadikan target. Ini bukan pelatihan seluruh percakapan Opus. Dataset bahasa dan UltraTerminal sebelumnya tetap digunakan sesuai [riwayat 2.0](LATIHAN-2.0.md) dan [2.2](LATIHAN-2.2.md). Dampak Opus secara terpisah belum diukur.

| Percobaan | Cocok persis pada data latihan | Kombinasi yang disisihkan |
|---|---:|---:|
| Awal | 146/146 | 6/9 |
| Rilis | 162/162 | 9/9 |

Putaran awal memberi batas 15 untuk tiga permintaan JavaScript sampai 12. Putaran kedua dimulai ulang dari bobot acak dan menambahkan 16 contoh perulangan dari nol. Tiga kombinasi JS dan enam halaman produk dengan warna merah atau jingga tetap di luar data latihan. Karena pengembangan mempertimbangkan hasil tersebut, ini uji internal dan tidak mengukur kemampuan menulis program bebas. Rilis memakai 300 langkah pada potongan Opus dan 900 langkah pada data terarah. Lihat [log pelatihan](latihan23.log).

Uji dekoder memakai fitur terstruktur. Uji terpisah mengirim permintaan bahasa Indonesia melalui asisten dan menjalankan 14 program aritmetika dan perulangan Python serta JavaScript setelah isi cocok persis dengan kode kecil yang ditinjau. Browser menguji unduhan halaman, CSS, tombol, formulir dan percakapan. Belum ada tolok ukur langsung pada laptop pengguna.

## Mengulang di CPU

Jalankan dari akar proyek memakai Python 3.12, PyTorch CPU, NumPy dan Node.js 18+. Gunakan Playwright dan Chromium untuk pengujian browser. Lokasi data di bawah merupakan contoh. Hasil pelatihan masuk ke direktori kandidat terpisah. Tes menggunakan model yang aktif di model/coder.json.

```bash
python training/kode23.py ../Reasoning87/full_train_no_reasoning.jsonl ../kandidat23
python training/cek23.py
python training/fungsi23.py
npm test
python training/browser22.py demo/Fadhips.html
```

Untuk melanjutkan latihan terarah dari bobot rilis, tambahkan model/coder.json sebagai argumen ketiga. Jalur ini memerlukan kosakata dan fitur yang sama. Gunakan salinan proyek untuk menguji kandidat, salin coder.json kandidat ke model/ dan jalankan python training/kemas_chat.py sebelum mengulang pengujian. Bandingkan dengan rilis sebelumnya dan gunakan soal baru agar pembaruan tidak hanya mengulang data yang telah dihafal.
