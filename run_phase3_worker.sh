#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
run=$1
worker_seed=$2
gpu=$3
gpu_uuid=$4
[[ "$run" =~ ^parallel\.[a-zA-Z0-9_]+$ && "$worker_seed" =~ ^[0-5]$ && "$gpu" =~ ^[0-9]+$ && "$gpu_uuid" =~ ^GPU-[a-f0-9-]+$ ]] || exit 2
base_dir="$here/artifacts/phase3_live/$run"
bank="$base_dir/memory_store"
run_dir="$base_dir/seed_$worker_seed"
socket_dir=${ANCHOR_SOCKET_DIR:-/tmp/anchor-rua-vision-$(id -u)}
name=anchor-p3-$(id -u)-$run-$worker_seed
module=anchor_rua.tests.test_03_part_memory
set -- --worker "$worker_seed" --record
source "$here/run_isaac.sh"
