# Eksperimen Fadhips AI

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
- Pelatihan membuat keluaran di folder ini. API tetap membaca model/ dan demo tetap menggunakan bobot yang tertanam di HTML. Hasil dapat bervariasi menurut versi pustaka dan perangkat.
