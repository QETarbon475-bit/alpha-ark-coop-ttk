#!/usr/bin/env bash
# the study's quick build (incremental, no LTO, own target dir); fails loudly
cd "$(dirname "$0")/../../engine" && CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_INCREMENTAL=true CARGO_TARGET_DIR=${LAB_TARGET:-/home/user/alpha/target-lab} \
  cargo build --release --offline --bin sh_env > /tmp/build_lab.log 2>&1 && echo built || { grep -E "^error" -A12 /tmp/build_lab.log; exit 1; }
