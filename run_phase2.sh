#!/usr/bin/env bash
set -euo pipefail
gpu=${1:?Usage: bash anchor_rua/run_phase2.sh GPU_INDEX [--capture-only]}
[[ $gpu =~ ^[0-9]+$ ]] || exit 2
shift
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out="$here/artifacts/phase2_live"
mkdir -p "$out"
run_dir=$(mktemp -d "$out/run.XXXXXXXX")
echo "Output: $run_dir"
module=anchor_rua.tests.test_02_manual_2pt
source "$here/run_isaac.sh"
test -f "$run_dir/report.json" || { echo "No fresh report"; exit 1; }
python3 "$here/tests/pour_report.py" "$run_dir"
