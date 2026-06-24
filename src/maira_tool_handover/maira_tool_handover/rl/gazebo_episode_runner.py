from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from maira_tool_handover.rl.evaluate_gazebo_motion_metrics import find_latest_metric_log, parse_log
from maira_tool_handover.rl.gazebo_policy_bridge import GazeboPolicySelection
from maira_tool_handover.rl.gazebo_reset_manager import cleanup_stale_processes


WORKSPACE_ROOT = Path("/home/zaryab_khan/maira_ws")
LAUNCH_FILE = WORKSPACE_ROOT / "src/maira_tool_handover/launch/sim_to_real_motion_sequence_demo.launch.py"


def _overlay_setup_shell() -> str:
    return (
        "source /opt/ros/jazzy/setup.bash && "
        "source /home/zaryab_khan/maira_ws/install/setup.bash && "
        "export PYTHONPATH=/home/zaryab_khan/maira_ws/src/maira_tool_handover${PYTHONPATH:+:$PYTHONPATH}"
    )


def _sanitized_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "QT_PLUGIN_PATH",
        "QT_QPA_PLATFORM_PLUGIN_PATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
    ):
        env.pop(key, None)
    path_entries = [entry for entry in env.get("PATH", "").split(":") if entry and ".venv/bin" not in entry]
    env["PATH"] = ":".join(path_entries)
    return env


@dataclass
class GazeboEpisodeConfig:
    episode_index: int
    mode: str
    headless: bool
    gui_final: bool
    timeout_sec: int
    reset_mode: str
    seed: int
    pickup_pose: tuple[float, float, float]
    place_pose: tuple[float, float, float]
    policy: GazeboPolicySelection


def _build_launch_command(config: GazeboEpisodeConfig) -> str:
    gui_value = "1" if config.gui_final else ("0" if config.headless else "1")
    visual_value = "1" if config.gui_final else "0"
    pickup_x, pickup_y, pickup_z = config.pickup_pose
    place_x, place_y, place_z = config.place_pose
    return (
        f"{_overlay_setup_shell()} && "
        f"cd {WORKSPACE_ROOT} && "
        f"export MAIRA_ALLOW_EXISTING_SIM=1 && "
        f"export MAIRA_GZ_GUI={gui_value} && "
        f"export MAIRA_VISUAL_VERIFY={visual_value} && "
        f"export MAIRA_PICKUP_X={pickup_x} && "
        f"export MAIRA_PICKUP_Y={pickup_y} && "
        f"export MAIRA_PICKUP_Z={pickup_z} && "
        f"export MAIRA_PLACE_X={place_x} && "
        f"export MAIRA_PLACE_Y={place_y} && "
        f"export MAIRA_PLACE_Z={place_z} && "
        f"timeout {config.timeout_sec} ros2 launch {LAUNCH_FILE}"
    )


def run_motion_only_episode(config: GazeboEpisodeConfig) -> dict:
    cleanup = cleanup_stale_processes()
    time.sleep(1.0)
    previous_log = find_latest_metric_log()
    command = _build_launch_command(config)
    started_at = time.monotonic()
    completed = subprocess.run(
        ["bash", "-lc", command],
        capture_output=True,
        text=True,
        env=_sanitized_subprocess_env(),
    )
    elapsed = time.monotonic() - started_at
    time.sleep(1.0)
    latest_log = find_latest_metric_log()
    parse_status = {"available": False, "metrics": None, "log_path": None, "parse_error": None}
    if latest_log is not None and latest_log != previous_log:
        try:
            parsed = parse_log(latest_log)
            parse_status = {
                "available": True,
                "metrics": parsed["metrics"],
                "log_path": str(latest_log),
                "parse_error": None,
            }
        except Exception as exc:  # pragma: no cover - diagnostics path
            parse_status["parse_error"] = repr(exc)
            parse_status["log_path"] = str(latest_log)

    success = bool(parse_status["available"] and parse_status["metrics"] and parse_status["metrics"].get("success") is True)
    failure_reason = None
    if not success:
        if completed.returncode == 124:
            failure_reason = "timeout"
        elif parse_status["parse_error"]:
            failure_reason = "metrics_parse_failed"
        elif completed.returncode != 0:
            failure_reason = "launch_failed"
        else:
            failure_reason = "episode_incomplete"

    return {
        "episode_index": config.episode_index,
        "episode_mode": config.mode,
        "seed": config.seed,
        "ordering_policy": config.policy.ordering_policy,
        "ordering_checkpoint": config.policy.ordering_checkpoint,
        "grasp_policy": config.policy.grasp_policy,
        "grasp_checkpoint": config.policy.grasp_checkpoint,
        "pickup_pose": {
            "x": config.pickup_pose[0],
            "y": config.pickup_pose[1],
            "z": config.pickup_pose[2],
        },
        "place_pose": {
            "x": config.place_pose[0],
            "y": config.place_pose[1],
            "z": config.place_pose[2],
        },
        "reset_mode": config.reset_mode,
        "cleanup": cleanup,
        "command": command,
        "elapsed_wall_time_s": elapsed,
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
        "metrics_available": parse_status["available"],
        "metrics_log_path": parse_status["log_path"],
        "metrics": parse_status["metrics"],
        "success": success,
        "failure_reason": failure_reason,
        "policy_notes": config.policy.notes,
    }
