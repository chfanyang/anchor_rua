#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
name=$1
worker_seed=$2
gpu=$3
gpu_uuid=$4
run_dir=$5
bank=$6
case_name=$7
[[ "$worker_seed" =~ ^[0-5]$ && "$gpu" =~ ^[1-7]$ && "$gpu_uuid" =~ ^GPU-[a-f0-9-]+$ ]] || exit 2
socket_dir=${ANCHOR_SOCKET_DIR:-/tmp/anchor-rua-vision-$(id -u)}
module=anchor_rua.tests.test_04a_evolve_and_runtime
set -- --seed "$worker_seed" --case "$case_name"
source "$here/run_isaac.sh"
