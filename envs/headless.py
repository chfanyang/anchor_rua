"""In-process RoboDojo setup. Isaac imports stay out of CPU replay and unit tests."""

import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from .robodojo_adapter import RoboDojoAdapter


def build_config(task_name: str, seed_dir: int, device: int):
    from env.global_configs import ENV_CONFIG_PATH, ROOT_DIR
    from omegaconf import OmegaConf
    from task.RoboDojo.task_registry import task_config_path
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    base = Path(ENV_CONFIG_PATH)
    cfg = load_yaml(base / "arx_x5.yml")
    cfg.update(
        task_name=task_name,
        num_envs=1,
        device_id=device,
        eval_batch=False,
        policy_name="anchor_rua",
        seed=seed_dir,
        additional_info="phase1",
    )
    cfg["observation"]["vision"].update(
        depth=False, approximate_depth=False, intrinsic_matrix=True, extrinsic_matrix=True
    )
    cfg["observation"]["robot"].update(joint_states=True, world_ee_state=True)
    components = {k: load_yaml(base / k / f"{name}.yml") for k, name in cfg["config"].items()}
    task = task_config_path(Path(ROOT_DIR) / "task/RoboDojo/config", task_name)
    config = OmegaConf.create(
        dict(
            **components,
            task_env=load_yaml(task),
            eval_cfg=cfg,
            deploy_cfg=dict(port=1, policy_name="anchor_rua"),
        )
    )
    config.sim.scene.num_envs = 1
    config, _ = process_config(process_randomization(config), task_name=task_name)
    config.sim.seed = [0]
    config.camera.default_frequency = cfg["observation"]["collect_freq"]
    # Override even task-specific annotators after process_config.
    config.camera.annotator = {
        "common": {"enabled": True, "rgb_capture": {"type": "rgb", "device": "cpu"}}
    }
    return config


class _LocalClient:
    """The simulator invokes the policy reset hook even with an in-process policy."""

    def __init__(self, **kwargs):
        pass

    def call(self, func_name):
        if func_name != "reset":
            raise ValueError(f"Unexpected policy call {func_name}")

    def close(self):
        pass


@contextmanager
def headless(
    task_name: str,
    *,
    seed_dir: int = 0,
    device: int = 0,
    observation_only: bool = False,
    local_ik: bool = False,
):
    root = Path(os.environ.get("ROBODOJO_ROOT", "~/RoboDojo")).expanduser().resolve()
    if not (root / "src/eval_client/eval_env.py").is_file():
        raise FileNotFoundError(f"Set ROBODOJO_ROOT to the simulator checkout (tried {root})")
    lab = root / "third_party/IsaacLab/source"
    paths = [
        root,
        root / "XPolicyLab",
        root / "third_party/curobo",
        lab / "isaaclab",
        lab / "isaaclab_assets",
        lab / "isaaclab_tasks",
        lab / "isaaclab_contrib",
    ]
    # RoboDojo's TiledCaptureManager allocates Warp buffers on CUDA even
    # when physics is on CPU. Fail before Kit can exit with a misleading 0.
    import torch

    if not torch.cuda.is_available() or not 0 <= device < torch.cuda.device_count():
        raise RuntimeError(
            f"RoboDojo RGB capture requires CUDA. Device {device} unavailable "
            f"({torch.cuda.device_count()} visible)."
        )
    with ExitStack() as stack:
        for path in reversed(paths):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
                stack.callback(sys.path.remove, str(path))
        app = _launch(device)
        stack.callback(app.close)
        from src.eval_client import eval_env

        config = build_config(task_name, seed_dir, device)
        if observation_only or local_ik:
            for robot in config.robot.robots:
                robot.need_planner = False
        with patch.object(eval_env, "WsModelClient", _LocalClient):
            env = eval_env.create_eval_env(config, app)
        stack.callback(env.close)
        # Skip native video writers. Only diagnostic PNGs are needed.
        with patch.object(env, "_stream_vision", lambda *args, **kwargs: None):
            yield RoboDojoAdapter(env, local_ik=local_ik)


def _launch(device):
    from env.camera_manager.capture.render_sync import zero_delay_kit_args
    from isaaclab.app import AppLauncher

    options = dict(
        headless=True,
        enable_cameras=True,
        device=f"cuda:{device}",
        kit_args="--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera "
        "--/renderer/multiGpu/enabled=false " + zero_delay_kit_args(),
    )
    if os.environ.get("ROBODOJO_SDK_EXPERIENCE"):
        options["experience"] = os.environ["ROBODOJO_SDK_EXPERIENCE"]
    return AppLauncher(**options).app
