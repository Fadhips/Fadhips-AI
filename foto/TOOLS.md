# Catatan tool Fadhips AI

Lingkungan yang diperiksa adalah Cloud pengembangan Fadhips. Tidak ada instalasi jarak jauh di laptop pengguna. Catatan ini menyertai proyek agar dapat digunakan lagi di sesi berikutnya.

## Kondisi awal pengembangan foto

- CPU setara 2 inti, batas RAM 8 GiB, tanpa CUDA dan tanpa perangkat /dev/dri. Tersedia sekitar 5,8 GiB disk saat pemeriksaan awal.
- Python 3.12.14 dan Node.js 24.22.3. Tool yang sudah tersedia mencakup NumPy 2.3.5, Pillow 13.0.0, SciPy 1.17.0, Playwright 1.62.0 dan Chromium.
- Node.js dipakai untuk API v1.4. Python dan PyTorch dipakai untuk pelatihan sebelumnya. Chromium dan Playwright dipakai untuk tes UI.
- Empat potret editorial bawaan v1.4 merupakan aset sintetis dari ImageGen. Aset tersebut berbeda dari bobot model.
- Nama paket transformers dan huggingface-hub di bawah menunjukkan instalasi pustaka. Instalasi tersebut tidak memublikasikan apa pun ke Hub.

## Instalasi sebelumnya yang terkonfirmasi dari log pip

- MarkupSafe-3.0.3 filelock-4.6.1 fsspec-2026.9.0 jinja2-3.1.6 networkx-3.7 torch-2.8.0+cpu
- hf-xet-1.8.2 huggingface-hub-0.36.2 regex-2026.12.19 requests-2.34.2 safetensors-0.8.0 tokenizers-0.22.2 tqdm-4.70.2 transformers-4.57.6 urllib3-2.8.1

## Fadhips Foto · Powered by Stability AI

- Paket baru di Cloud melalui pip adalah diffusers 0.35.2, accelerate 1.12.0, importlib_metadata 10.2.0, lazy-importer 0.1.0 dan zipp 4.1.2.
- Pengujian memakai Python 3.12.14, torch 2.8.0+cpu, transformers 4.57.6, NumPy 2.3.5, Pillow 13.0.0 dan safetensors 0.8.0. Chromium dan Playwright menguji antarmuka. ImageMagick dipakai untuk meninjau hasil.
- Model pralatih stabilityai/sd-turbo FP16 dari Hugging Face, revisi b261bac6fd2cf515557d5d0707481eafa0485ec2. Daftar file dan checksum ada di manifest.json. Server memproses gambar secara lokal.
- Mulai.sh memasang dependensi dalam .venv dan mencatat versi aktual di tool-lokal.txt setelah instalasi berhasil. Folder sd-turbo menyimpan model. Jangan bagikan api.key.
