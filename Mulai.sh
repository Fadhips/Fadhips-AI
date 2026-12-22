#!/bin/bash
set -eu
cd "$(dirname "$0")"
pilihan=${1:-}
if [[ -z "$pilihan" ]]; then
  printf '%s\n' 'Fadhips AI 1.6.1' \
    '1  Ringan (bawaan) • Chat, Pixel dan Diffusion. Tanpa Python atau unduhan model foto.' \
    '2  Lengkap • Semua fitur ringan + SD-Turbo. Unduhan bobot 2,6 GB, siapkan 7 GB ruang kosong.' \
    '0  Keluar'
  read -r -p 'Pilih [1] ' pilihan || pilihan=1
fi
case "${pilihan:-1}" in
  1|--ringan) lengkap=0 ;;
  2|--lengkap) lengkap=1 ;;
  0) exit 0 ;;
  *) echo 'Gunakan bash Mulai.sh --ringan atau --lengkap'; exit 2 ;;
esac
if ! command -v node >/dev/null || ! node -e 'process.exit(Number(process.versions.node.split(".")[0])>=18?0:1)'; then
  echo 'Untuk API, pasang Node.js 18 atau lebih baru. Di Linux Mint 22 gunakan sudo apt install nodejs'
  echo 'Chat offline juga bisa dibuka langsung dari demo/Fadhips.html'
  exit 1
fi
if ((lengkap)); then
  if ! bash foto/Mulai.sh --siapkan; then
    echo 'Persiapan foto gagal. Mode ringan tetap tersedia. Pilih 2 untuk mencoba lagi.' >&2
    lengkap=0
  fi
fi
echo 'Chat offline tersedia di demo/Fadhips.html'
if [[ -n ${DISPLAY:-}${WAYLAND_DISPLAY:-} ]] && command -v xdg-open >/dev/null && [[ ${FADHIPS_BROWSER:-1} != 0 ]]; then
  xdg-open "$PWD/demo/Fadhips.html" >/dev/null 2>&1 || true
fi
if ((!lengkap)); then exec node server.js; fi
node server.js &
chat=$!
args=()
if [[ ${FADHIPS_BROWSER:-1} = 0 ]]; then args+=(--no-browser); fi
foto/.venv/bin/python foto/server.py "${args[@]}" &
foto=$!
bersihkan_server() {
  kill "$chat" "$foto" 2>/dev/null || true
  wait "$chat" "$foto" 2>/dev/null || true
}
trap bersihkan_server EXIT
trap 'exit 130' INT TERM
wait -n "$chat" "$foto"
