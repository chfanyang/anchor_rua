#!/usr/bin/env bash
# Run from the GPU host with the existing local RoboDojo / Isaac Sim 5.1 installation.
set -euo pipefail
gpu=${1:?Usage: bash anchor_rua/run_phase1.sh GPU_INDEX}
[[ $gpu =~ ^[0-9]+$ ]] || { echo 'Expected a numeric GPU index' >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out="$here/artifacts/phase1_live"
mkdir -p "$out"
# Kit can exit before Python reports a failure. Require fresh artifacts.
run_dir=$(mktemp -d "$out/run.XXXXXXXX")
echo "Phase 1 output during capture: $run_dir"
module=anchor_rua.tests.test_01_reprojection
shift
source "$here/run_isaac.sh"

python3 - "$run_dir" <<'PY'
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
report = json.loads((folder / "report.json").read_text())
print(json.dumps({k: v for k, v in report.items() if k not in ("ee", "markers")}, indent=2))
if report["source"]["mode"] != "live" or report["phase1_accepted"] is not True:
    sys.exit("Phase 1 failed")
for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
    if not (folder / f"{name}.png").stat().st_size:
        sys.exit(f"Missing image for {name}")
PY
mv "$run_dir"/cam_*.png "$run_dir"/report.json "$out/"
rmdir "$run_dir"
echo "Phase 1 passed. Diagnostics: $out"
