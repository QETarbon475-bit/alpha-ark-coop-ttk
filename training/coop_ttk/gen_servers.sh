#!/bin/bash
# The placement service (train/gen/serve_gen.py, placement-v0.2.0, greedy layouts) coop_ttk.mjs asks for every round's layout.
#   gen_servers.sh [port …]   (default 8881); PY = a python with numpy + torch; log: runs/coop_ttk/gen_<port>.log
cd "$(dirname "$0")/../.." || exit 1
mkdir -p runs/coop_ttk
export SP_REPO=${SP_REPO:-$PWD/third_party/Stronghold-Protocol-dev} SH_TABLES=$PWD/engine/tables_v3_1_1.json ECON_VERSION=act3autochess@V3_1_1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for p in "${@:-8881}"; do
  nohup "${PY:-python3}" training/train/gen/serve_gen.py models/placement-v0.2.0.pt "$p" --mode b --rate-b 0 --threads 1 > "runs/coop_ttk/gen_$p.log" 2>&1 < /dev/null &
done
