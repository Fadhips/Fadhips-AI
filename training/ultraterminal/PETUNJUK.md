# UltraTerminal untuk Fadhips AI

Paket opsional ini memasang katalog 4.923 tugas dan satu contoh simulator Raft. Pemasangan terpisah dari chatbot. Model Fadhips tidak dilatih atau diubah.

Pada Linux Mint 22 dengan Python 3.12, python3.12-venv, pip, curl dan Docker Engine aktif dengan Compose v2, ekstrak ZIP lalu jalankan dari folder berisi pasang.sh tanpa sudo.

```bash
bash pasang.sh
```

Instalasi pertama membutuhkan internet. Skrip membuat .venv, memasang paket Python sesuai requirements.txt, mengunduh katalog dan contoh dari [revisi tetap](https://huggingface.co/datasets/harness-hub/UltraTerminal/tree/bcf9795872190c41f407e20f54dbb053e0b2c298), memeriksa SHA-256, lalu menguji solusi referensi contoh dalam Docker tanpa akses jaringan. Harbor 0.31.0 tersedia untuk membaca format tugas. Untuk contoh ini Harbor menolak network_mode no-network pada Docker sehingga uji.sh memakai Docker secara langsung. Berkas pytest dipasang di dalam kontainer dari wheels lokal. Docker akan mengunduh image jika belum tersedia.

Untuk memeriksa ulang setelah instalasi gunakan:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python periksa.py
bash uji.sh
```

Data berada di data/tasks.jsonl dan empat berkas per kelompok. Katalog berisi instruksi dan metadata. Hanya berkas tugas cli-raft-log-sim dan image pendukungnya yang ikut dipasang. Tugas lain dapat membutuhkan dependensi berbeda dan sebagian tidak memiliki image siap pakai. Periksa LICENSES.md, source_license, usage dan training_admissible sebelum memilih data. Jangan jalankan kode dari tugas yang belum ditinjau langsung pada mesin utama.
