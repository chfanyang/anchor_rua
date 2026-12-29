#!/usr/bin/env bash
# Detached Kit lifetime. Collect using the actual container exit code even if a terminal disconnects.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out="$here/artifacts/phase3_live"
mkdir -p "$out"
if [[ ${1:-} == collect ]]; then
    [[ $2 =~ ^run\.[a-zA-Z0-9]{8}$ ]] || exit 2
    run_dir="$out/$2"
    name=anchor-p3-$(id -u)-$2
    docker wait "$name" > "$run_dir/container.exit"
    docker logs "$name" > "$run_dir/isaac.log" 2>&1
    code=$(cat "$run_dir/container.exit")
    [[ $code == 0 ]] || exit "$code"
    python3 "$here/tests/phase3_report.py" "$run_dir"
    # Publish only accepted batches. Never replace an operator's local store.
    if [[ ! -e "$here/memory_store" && ! -L "$here/memory_store" ]]; then
        ln -s "artifacts/phase3_live/$2/memory_store" "$here/memory_store"
    fi
    if [[ ! -e "$out/latest" || -L "$out/latest" ]]; then
        ln -sfn "$2" "$out/latest"
    fi
    exit
fi
gpu=${1:-5}
[[ $gpu =~ ^[0-9]+$ ]] || exit 2
if [[ $# -gt 0 ]]; then shift; fi
socket_dir=${ANCHOR_SOCKET_DIR:-/tmp/anchor-rua-vision-$(id -u)}
test -S "$socket_dir/vision.sock" || { echo 'Run run_vision.sh first' >&2; exit 1; }
run_dir=$(mktemp -d "$out/run.XXXXXXXX")
name=anchor-p3-$(id -u)-${run_dir##*/}
echo "Output: $run_dir"
module=anchor_rua.tests.test_03_part_memory
source "$here/run_isaac.sh"
echo "Collect with bash anchor_rua/run_phase3.sh collect ${run_dir##*/}"
