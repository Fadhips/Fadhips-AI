#!/bin/bash
set -eu
cd "$(dirname "$0")"
if ! command -v node >/dev/null || ! node -e 'process.exit(Number(process.versions.node.split(".")[0])>=18?0:1)'; then
  echo 'Pasang Node.js 18 atau lebih baru. Di Linux Mint 22 gunakan sudo apt install nodejs'
  exit 1
fi
exec node server.js
