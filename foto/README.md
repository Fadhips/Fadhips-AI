# Fadhips Foto
Powered by Stability AI

Studio gambar pendamping Fadhips AI. Aplikasi ini berjalan terpisah dari chatbot, dengan server Python dan API key sendiri. SD-Turbo sudah dilatih oleh Stability AI. Fadhips menjalankan bobot tersebut di CPU lokal tanpa biaya API.

## Mulai di Linux Mint 22.2 x86_64

1. Ekstrak ZIP. Buka terminal di folder yang berisi Mulai.sh. Siapkan Python 3.12, koneksi internet untuk instalasi awal dan sekitar 7 GB ruang kosong.
2. Jalankan `bash Mulai.sh`. Jika modul venv belum tersedia, jalankan `sudo apt install python3-venv` lalu ulangi. Pemasang membuat .venv, memasang PyTorch CPU dan dependensi, lalu mengunduh sekitar 2,6 GB model dari [sumber resmi](https://huggingface.co/stabilityai/sd-turbo). Baca LICENSE-Stability.md dan ketentuan di laman model sebelum memakai. Jika unduhan terputus, jalankan lagi perintah yang sama.
3. Biarkan terminal terbuka. Kunjungi http://127.0.0.1:8790/ bila browser belum terbuka. Pada RAM 8 GB tutup aplikasi berat dan mulai dengan 384×384. Pilih contoh Kopi lalu klik **Buat foto**. Simpan dengan **Unduh PNG** sebelum mengganti hasil. Ctrl+C di terminal menghentikan server.
4. Untuk sesi selanjutnya gunakan perintah yang sama. Jika semua berkas sudah lengkap, aplikasi berjalan offline. Pemeriksaan integritas model saat mulai bisa memakan waktu.

## Menggunakan referensi

Pilih 1–5 gambar JPEG, PNG atau WebP hingga 6 MB dan 25 megapiksel per gambar. Klik thumbnail untuk memilih acuan utama. Model memotong bagian tengah menjadi persegi lalu mengolahnya bersama deskripsi. Referensi tambahan hanya memengaruhi warna dan kontras melalui penyesuaian statistik setelah generasi. Duplikat diabaikan. Server tidak menyimpan foto masukan atau melatih ulang model.

Pilih **Sedikit** untuk mempertahankan bentuk, **Sedang** untuk eksperimen awal atau **Banyak** untuk memperbesar perubahan. Gunakan prompt bahasa Inggris singkat. Ulangi dengan seed yang sama saat membandingkan pengaturan. Kemiripan wajah, detail kecil, tulisan dan kepatuhan pada prompt bisa bervariasi. Gunakan gambar yang berhak kamu pakai. Studio ditujukan untuk gambar umum dan potret berpakaian lengkap. Filter kata terbatas dan model ini tidak menyertakan pemeriksa visual. Tinjau hasil sebelum dibagikan.

## API lokal

Server hanya mendengarkan di loopback. Setiap pengguna Linux memperoleh kunci sendiri di ~/.config/fadhips-foto/api.key. Jaga kerahasiaannya. Studio menggunakan token sesi lokal. Jangan membuka server ke internet. Di terminal kedua dari folder yang sama, coba salah satu perintah berikut.

```bash
python3 contoh_api.py "a ceramic coffee mug by a sunny window"
python3 contoh_api.py "a vintage car on a foggy road" contoh/mobil.png
```

Kirim POST ke `http://127.0.0.1:8790/v1/images/generations` dengan Authorization Bearer dan JSON. Kolom prompt wajib. Parameter opsional mencakup model fadhips-foto, size 384x384 atau 512x512, seed 0–4294967295, references berupa daftar base64 dan strength 0.25, 0.5 atau 0.75. PNG dikembalikan dalam data[0].b64_json. Server menjalankan satu permintaan setiap kali. Jika muncul 429 tunggu hingga proses selesai.

## Contoh pengujian

- mobil.png memakai seed 52, 512×512 dan prompt “a red classic car parked on a quiet winding mountain road at golden hour, distant pine trees and mist, shot on film”.
- kopi.png memakai seed 146, 384×384 dan prompt “a ceramic mug of coffee by a sunlit window, rustic wooden table, close up, cozy cafe”.
- Pada CPU Xeon Cloud kedua proses tersebut masing-masing sekitar 85 detik termasuk pemuatan awal dan 39 detik setelah model dimuat. Memori puncak proses sekitar 3,4 GiB. Intel i3-1215U belum diuji dan bisa jauh lebih lambat.

Untuk memeriksa paket jalankan `sha256sum -c SHA256SUMS`. Setelah instalasi gunakan `.venv/bin/python uji.py` untuk uji validasi. Lihat TOOLS.md untuk riwayat instalasi.

Variasi dalam contoh/variasi.png menggunakan mobil.png sebagai acuan utama, kopi.png untuk warna dan salinan mobil.png yang diabaikan. Prompt “a blue vintage car on a winding mountain road, pine forest, morning mist”, seed 41, strength 0.5, 512×512. Komposisi tetap mirip dan bentuk mobil berubah. Mobil masih merah meski prompt meminta biru. Coba perubahan Banyak jika warna objek lebih penting daripada bentuk.
