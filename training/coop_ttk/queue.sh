#!/usr/bin/env bash
# arms one after another: queue.sh <games> <seed0> <file with "name<TAB>LAB json" lines>
cd "$(dirname "$0")/../.."
[ -x "${LAB_BIN:-engine/target/release/sh_env}" ] || { echo "no program at ${LAB_BIN:-engine/target/release/sh_env}"; exit 1; }
while IFS=$'\t' read -r name lab; do [ -z "$name" ] && continue; [ -s "runs/lab/$name.jsonl" ] && [ "$(wc -l < "runs/lab/$name.jsonl")" -ge "$1" ] && continue
  bash training/coop_ttk/lab.sh "runs/lab/$name" "$1" "$2" "$lab"; done < "$3"
