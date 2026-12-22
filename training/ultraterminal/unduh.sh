#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=https://huggingface.co/datasets/harness-hub/UltraTerminal/resolve/bcf9795872190c41f407e20f54dbb053e0b2c298
while read -r hash file; do
  if echo "$hash  $file" | sha256sum --status -c - 2>/dev/null; then continue; fi
  mkdir -p "$(dirname "$file")"
  if [[ $file == wheels/* ]]; then
    name=${file##*/}
    python3.12 -m pip download --no-deps --only-binary=:all: -d wheels "${name%%-*}==$(cut -d- -f2 <<<"$name")"
  else
    curl -fLsS --retry 3 --proto '=https' "$base/$file" -o "$file.part"
    echo "$hash  $file.part" | sha256sum --check --quiet -
    mv "$file.part" "$file"
  fi
done < paket.sha256
sha256sum --quiet -c paket.sha256
