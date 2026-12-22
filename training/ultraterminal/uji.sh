#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c paket.sha256
cd tasks/cli-raft-log-sim
image=cr.hf.co/harness-hub/uth-base@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217
docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
# Hanya berkas contoh yang masuk ke kontainer, tanpa memasang direktori host.
tar cf - solution tests environment/workspace -C ../.. wheels | docker run -i --rm --network none --memory 2g --cpus 2 --pids-limit 128 --security-opt no-new-privileges "$image" bash -euc '
cd /
tar xf -
python3 -m pip install --no-index --find-links=/wheels pytest==8.4.2
cp -r /environment/workspace /workspace
printf "#!/bin/sh\nexport PYTHONPATH=/workspace\nexec python3 -m raftsim \"\$@\"\n" > /usr/local/bin/raftsim
chmod +x /usr/local/bin/raftsim
cd /workspace
bash /solution/solve.sh
bash /tests/test.sh
test "$(cat /logs/verifier/reward.txt)" = 1'
