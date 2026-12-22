#!/usr/bin/env bash
# One arm of the 复奏 study on the Rust engine: GAMES co-op matches (终极模拟, the four ported strategies, every seat the economy net, greedy),
# the 复奏 seat bent by the rules in LAB_JSON (engine/src/lab.rs) → <out>.jsonl, one line per match.
#   bash training/coop_ttk/lab.sh <out without .jsonl> <games> <seed0> [LAB_JSON] ; JOBS (4), LAB_NET, LAB_BIN
cd "$(dirname "$0")/../.." || exit 1
OUT=$(realpath -m "$1"); GAMES=$2; S0=$3; export LAB=${4:-}
set +eu; export ECON_MODE=mode_multi_abyss; source env.sh > /dev/null 2>&1
export ECON_OFFER_WAIT=1 SH_ITEM_ROW=1 ECON_ITEM_DESTROY=0 ECON_OFFER_FEAT=1 ECON_MERGE_FEAT=1 SH_COCOON_FIX=1 SH_NO_AUTOSELL=1 SH_DEV_FIXES=all SH_OFFER_LOCK=1 \
  SH_LIVE_LAYERS=all SH_REAL_FIXES=all SH_MAP_FEAT=1 ECON_NO_ITEM_SELL=1 SH_BOSSES=1 SH_LITE=1 OMP_NUM_THREADS=1
mkdir -p "$(dirname "$OUT")"; rm -f "$OUT.jsonl"; export LAB_OUT="$OUT.jsonl"
T=$(mktemp -d); "${LAB_BIN:-engine/target/release/sh_env}" "$T" policy "$GAMES" "$S0" "${LAB_NET:-models/econ-v0.3.1}" 1 "${JOBS:-4}" > "$OUT.log" 2>&1; rc=$?
[ -n "${LAB_KEEP:-}" ] && cp "$T/games.json" "$OUT.games.json"
rm -rf "$T"; echo "$(basename "$OUT") exit $rc lines $(wc -l < "$OUT.jsonl")"
