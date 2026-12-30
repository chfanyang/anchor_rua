# AnchorRUA (`v2-decoupled-evo`)

Decoupled dual-track evolution harness ($\Pi_{\text{perc}}$ perception track + $\Pi_{\text{manip}}$ manipulation track) for pure-RGB bimanual manipulation on RoboDojo (ARX X5, Isaac Sim 5.1).

## Architecture

- **`core/`** — Runtime-only, task-agnostic, zero simulator/oracle/harness imports:
  - `types.py`: `Scene3D` / `Object3D` handshake contract, `PartFrame`, `ObstacleCylinder`, `CameraFrame`, `MotionSpec`.
  - `perception_base.py`: `PerceptionProvider` ABC.
  - `kinematics.py`: Pure-NumPy 10-seed DLS IK, measured 6-joint hard limits, table-clearance check, SLERP `line_path` (`0.6 rad` wrist-flip guard), empty-gripper 180° flip, `joint_margins`, and pure-RGB camera calibration constants.
  - `robot_api.py`: Thin atomic `RobotAPI` (`perceive`, `get_tcp`, `get_joint_state`, `solve_ik`, `move_tcp`, `move_waypoints`, `wait_steps`, `set_gripper`, `return_home`, `lock_part`, `check_cylinder_collision`, `compute_detour_xy`).
  - `rigid_chain.py`: Dual-arm rigid transform chain for held objects.
  - `part_geometry.py`: Noise-robust 3D point-cloud geometric archetypes (`fit_constricted_neck`, `fit_circular_rim`, `fit_protruding_loop`, `fit_protruding_pegs`, `build_obstacle_cylinders`, 2.5D collision/detour helpers).
  - `graph.py`: Lightweight pure-Python Graph-as-Policy executor (`NodeSpec`, `NodeResult`, `Graph`, `GraphExecutor`, lifecycle hooks).
  - `rgb_geometry.py`: Pure pinhole projection and stereo triangulation core.
- **`envs/`** — RoboDojo adapter and strictly isolated visible-surface Oracle:
  - `base_adapter.py`, `headless.py`, `robodojo_adapter.py`.
  - `oracle/privileged_provider.py`: `VisibleSurfaceOracleProvider` (multi-camera Z-buffer visible surface clouds, zero hidden shells or metadata rotation leakage).
- **`harness/`** — Offline-only evaluation, diagnostics, briefing, versioning, and gating (never imported at deployment):
  - `evidence.py`: Per-step `steps.jsonl`, `joint_margin`/`pinned_joints`, privileged task snapshots, per-node slicing.
  - `report.py`: `evaluation_report.json` (`failure_summary`, `graph_analysis`, `paired_success_failure`, 95% Wilson CI), `slim_trace`, and strict Dev vs Held-Out redaction.
  - `briefing.py`: Dev-seed measured `briefing.json` & `briefing.md`.
  - `library.py`: Dual-track (`perception` / `manipulation`) SHA256 content-addressed immutable library (`0o444`).
  - `gate.py`: Paired Val Zero-Regression Gate for both manipulation and perception tracks.
  - `slots.py`: `flock` + `nvidia-smi` multi-GPU slot scheduler.
  - `runner.py`: End-to-end CLI runner for briefing + Dev/Held-Out rollouts.
- **`services/`** — Isolated Unix-socket pure-RGB vision server & client (`vision_server.py`, `vision_client.py`, `run_vision.sh`).
- **`tasks/`** — Minimal Graph-as-Policy task definitions (`pour_liquid_into_cup.py`, `hang_mugs.py`).
- **`tests/`** — CPU unit tests and AST anti-cheat gate (`test_anti_cheat.py`, `test_kinematics_and_robot_api.py`, `test_graph.py`, `test_harness.py`, `test_chain.py`, `test_adapter.py`, `test_geometry.py`).

## Quick Commands

```bash
# CPU unit tests + static AST anti-cheat gate
PY=/mnt/hwdata/wangsen/codex/envs/state-forking-isaac51-p0b/bin/python
"$PY" -m unittest discover -s anchor_rua/tests -t . -v

# GPU Harness dry run (Isaac Sim 5.1 Docker)
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y TMPDIR=/tmp/anchor-rua-gpu0
here=$PWD/anchor_rua run_dir=$here/artifacts/harness_dryrun/pour_liquid_into_cup gpu=0 module=anchor_rua.harness.runner
set -- --task pour_liquid_into_cup --dev-seeds 0 1 2 --heldout-seeds 3
source "$here/run_isaac.sh"
```
