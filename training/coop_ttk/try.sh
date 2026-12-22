#!/usr/bin/env bash
# quick looks at rule-player settings: try.sh <games> <seed0> <name=bot.json[@a-b][%kind,kind]> …   all at once, JOBS each (1); arms land in runs/lab/_<name>.jsonl
cd "$(dirname "$0")/../.." || exit 1
N=$1; S=$2; shift 2; F=()
for a in "$@"; do n=${a%%=*}; f=${a#*=}; w=""; k=""; [[ $f == *%* ]] && { k=${f#*%}; f=${f%%%*}; }; [[ $f == *@* ]] && { w=${f#*@}; f=${f%@*}; }
  (JOBS=${JOBS:-1} LAB_BIN=${LAB_BIN:-/home/user/alpha/target-lab/release/sh_env} LAB_BOT="$(realpath "$f")" LAB_BOT_R=$w LAB_BOT_K=$k bash training/coop_ttk/lab.sh "runs/lab/_$n" "$N" "$S" "${LAB_JSON:-}" > /dev/null) & F+=("runs/lab/_$n.jsonl"); done; wait
/home/user/alpha/venv/bin/python -B training/coop_ttk/arms.py runs/lab/base.jsonl "${F[@]}"
