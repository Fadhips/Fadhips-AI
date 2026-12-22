#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PIP_DISABLE_PIP_VERSION_CHECK=1
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
bash unduh.sh
HF_HUB_OFFLINE=1 .venv/bin/python periksa.py
.venv/bin/harbor --version
docker version --format '{{.Server.Version}}'
docker compose version
bash uji.sh
