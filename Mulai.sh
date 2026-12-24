#!/bin/bash
set -eu
cd "$(dirname "$0")"
pilihan=${1:-}
if [[ -z "$pilihan" ]]; then
  printf '%s\n' 'Fadhips AI 3.0' \
    '1  Ringan (bawaan) • Chat, Pixel dan Diffusion. Tanpa Python.' \
    '2  Medium • Transformer 26,75 juta parameter melalui Ollama lokal (eksperimental)' \
    '3  Terminal • Chat dan eksekusi Python di Docker sementara' \
    '0  Keluar'
  read -r -p 'Pilih [1] ' pilihan || pilihan=1
fi
case "${pilihan:-1}" in
  1|--ringan) medium=0 ;;
  2|--medium) medium=1 ;;
  3|--terminal) medium=0; pilihan=3 ;;
  0) exit 0 ;;
  *) echo 'Gunakan bash Mulai.sh --ringan, --terminal atau --medium'; exit 2 ;;
esac
if ! command -v node >/dev/null || ! node -e 'process.exit(Number(process.versions.node.split(".")[0])>=18?0:1)'; then
  echo 'Untuk API, pasang Node.js 18 atau lebih baru. Di Linux Mint 22 gunakan sudo apt install nodejs'
  echo 'Chat offline juga bisa dibuka langsung dari demo/Fadhips.html'
  exit 1
fi
if [[ "$pilihan" = 3 ]]; then
  image=$(node -p "require('./terminal').image")
  if ! command -v docker >/dev/null || ! docker info >/dev/null 2>&1; then
    echo 'Terminal memerlukan Docker Engine yang aktif. Chat tetap tersedia.' >&2
  elif ! docker image inspect "$image" >/dev/null 2>&1; then
    docker pull "$image" || echo 'Image terminal belum tersedia. Chat tetap tersedia.' >&2
  fi
fi
if ((medium)); then
  export OLLAMA_HOST=127.0.0.1:11434
  if ! command -v ollama >/dev/null; then
    echo 'Pasang Ollama dari https://ollama.com/download lalu ulangi pilihan 2.' >&2
    exit 1
  fi
  if ! ollama list >/dev/null 2>&1; then
    echo 'Jalankan ollama serve di terminal lain, lalu ulangi pilihan 2.' >&2
    exit 1
  fi
  ollama create fadhips-medium:3.0 -f Modelfile
  export FADHIPS_MEDIUM=1
fi
echo 'Chat offline tersedia di demo/Fadhips.html'
if [[ -n ${DISPLAY:-}${WAYLAND_DISPLAY:-} ]] && command -v xdg-open >/dev/null && [[ ${FADHIPS_BROWSER:-1} != 0 ]]; then
  export FADHIPS_BROWSER=1
fi
exec node server.js
