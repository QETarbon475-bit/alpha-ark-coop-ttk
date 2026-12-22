#!/usr/bin/env bash
# Self-play training of the co-op kill-time net: ITERS rounds of GAMES sampled matches (coop_ttk.mjs), each played by the newest net,
# each followed by one update on all matches so far (ppo_ttk.py). Resumable: finished matches and finished updates are kept.
#   PY=<python with torch> bash training/coop_ttk/train.sh <run dir> [iters=5] [games=40] [seed0=22000000]
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=${1:?run dir}; ITERS=${2:-5}; GAMES=${3:-40}; S0=${4:-22000000}; PY=${PY:-python3}
mkdir -p "$RUN"; [ -f "$RUN/net_0.pt" ] || cp models/econ-v0.3.1.pt "$RUN/net_0.pt"
dirs=()
for ((i = 0; i < ITERS; i++)); do
  [ -f "$RUN/net_$i" ] || "$PY" training/coop_ttk/ppo_ttk.py export "$RUN/net_$i.pt" "$RUN/net_$i"
  node training/coop_ttk/coop_ttk.mjs "$RUN/it$i" "$RUN/net_$i" "$GAMES" $((S0 + i * 1000)) "${JOBS:-4}" --sample 1 --guide 1
  dirs+=("$RUN/it$i")
  [ -f "$RUN/net_$((i + 1)).pt" ] || "$PY" training/coop_ttk/ppo_ttk.py update "$RUN/net_$i.pt" "$RUN/net_$((i + 1)).pt" "${dirs[@]}"
done
"$PY" training/coop_ttk/ppo_ttk.py export "$RUN/net_$ITERS.pt" "$RUN/net_$ITERS"
echo "trained: $RUN/net_$ITERS"
