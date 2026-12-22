#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv || { echo "Di Mint 22, jalankan sudo apt install python3-venv"; exit 1; }
fi
source .venv/bin/activate
if [ ! -e .venv/.lengkap ]; then
 python -m pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
 python -m pip install --no-cache-dir -r requirements.txt
 python -c "from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline"
 python -m pip freeze > tool-lokal.txt
 touch .venv/.lengkap
fi
python unduh.py
if [[ ${1:-} == --siapkan ]]; then exit 0; fi
exec python server.py
