from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from maira_tool_handover.rl.gazebo_episode_runner import WORKSPACE_ROOT, _overlay_setup_shell, _sanitized_subprocess_env
from maira_tool_handover.rl.gazebo_motion_bridge import GazeboMotionBridge, TOOL_GRASP_CONFIG
from maira_tool_handover.rl.gazebo_rl_env import GazeboRLEnv, GazeboRLEnvConfig
from maira_tool_handover.rl.gazebo_tool_scene_manager import MODELS_ROOT, TOOL_CLASS_CONFIG, SpawnedTool


REQUESTED_TOOLS = ["screwdriver", "hammer", "wrench"]
SOURCE_POSES = {
    "screwdriver": (0.575, -0.115, 0.372, 0.0),
    "hammer": (0.475, -0.040, 0.372, 0.0),
    "wrench": (0.592, 0.055, 0.372, 0.0),
}
PLACE_TARGETS = {
    "screwdriver": (0.450, 0.385, 0.360),
    "hammer": (0.450, 0.500, 0.360),
    "wrench": (0.450, 0.615, 0.360),
}
LOG_ROOT = (
    WORKSPACE_ROOT
    / "src/maira_tool_handover/maira_tool_handover/rl/logs/multi_tool_visual_demo"
)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _visual_model_path(tool_class: str) -> Path:
    path = MODELS_ROOT / f"visual_demo_{tool_class}" / f"visual_demo_{tool_class}.sdf"
    if path.exists():
        return path
    return MODELS_ROOT / tool_class / f"{tool_class}.sdf"


def _build_fixed_spawn_plan() -> list[SpawnedTool]:
    plan: list[SpawnedTool] = []
    for tool_class in REQUESTED_TOOLS:
        x, y, z, yaw = SOURCE_POSES[tool_class]
        config = TOOL_CLASS_CONFIG[tool_class]
        plan.append(
            SpawnedTool(
                name=tool_class,
                tool_class=tool_class,
                x=x,
                y=y,
                z=z,
                yaw=yaw,
                sdf_path=str(_visual_model_path(tool_class)),
                difficulty=float(config["difficulty"]),
                risk=float(config["risk"]),
            )
        )
    return plan


def _tool_by_class(tools: list[dict[str, Any]], tool_class: str) -> dict[str, Any]:
    for tool in tools:
        if tool.get("class") == tool_class or tool.get("name") == tool_class:
            return tool
    raise RuntimeError(f"Tool {tool_class} is not available in Gazebo pose list: {tools}")


def _tools_from_plan(plan: list[SpawnedTool]) -> list[dict[str, Any]]:
    return [
        {
            "name": tool.name,
            "class": tool.tool_class,
            "position": [tool.x, tool.y, tool.z],
            "orientation": [0.0, 0.0, 0.0, 1.0],
            "available": True,
            "difficulty": tool.difficulty,
            "risk": tool.risk,
            "real_pose_available": False,
        }
        for tool in plan
    ]


def _run_overlay_command(command: str, timeout_sec: float = 90.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-lc", f"{_overlay_setup_shell()} && {command}"],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
        env=_sanitized_subprocess_env(),
    )


def _spawn_fixed_tools(plan: list[SpawnedTool]) -> list[dict[str, Any]]:
    results = []
    platform_path = MODELS_ROOT / "place_platform" / "place_platform.sdf"
    platform_command = (
        "ros2 run ros_gz_sim create "
        "-name visual_demo_target_platform "
        f"-file {platform_path} "
        "-x 0.45 -y 0.50 -z 0.10"
    )
    platform_result = _run_overlay_command(platform_command, timeout_sec=90.0)
    results.append(
        {
            "tool": {"name": "visual_demo_target_platform", "sdf_path": str(platform_path)},
            "returncode": platform_result.returncode,
            "stdout": platform_result.stdout[-2000:],
            "stderr": platform_result.stderr[-2000:],
            "success": platform_result.returncode == 0,
        }
    )
    if platform_result.returncode != 0:
        raise RuntimeError(f"Failed to spawn visual target platform: {platform_result.stderr[-1000:]}")
    time.sleep(0.4)
    for tool in plan:
        command = (
            "ros2 run ros_gz_sim create "
            f"-name {tool.name} "
            f"-file {tool.sdf_path} "
            f"-x {tool.x} -y {tool.y} -z {tool.z} -Y {tool.yaw}"
        )
        completed = _run_overlay_command(command, timeout_sec=90.0)
        results.append(
            {
                "tool": asdict(tool),
                "returncode": completed.returncode,
                "stdout": completed.stdout[-2000:],
                "stderr": completed.stderr[-2000:],
                "success": completed.returncode == 0,
            }
        )
        if completed.returncode != 0:
            raise RuntimeError(f"Failed to spawn {tool.name}: {completed.stderr[-1000:]}")
        time.sleep(0.4)
    return results


def _grasp_action(tool_class: str) -> list[float]:
    close_fraction = float(TOOL_GRASP_CONFIG[tool_class]["default_close_fraction"])
    return [0.0, 0.0, 0.0, 0.0, close_fraction]


def _selected_tool_for_motion(selected_tool: dict[str, Any]) -> dict[str, Any]:
    motion_tool = dict(selected_tool)
    if motion_tool.get("class") == "hammer":
        motion_tool["disable_preferred_orientation"] = True
    return motion_tool


def _query_final_poses(env: GazeboRLEnv, plan: list[SpawnedTool]) -> dict[str, Any]:
    try:
        return {
            item["name"]: {
                "position": item.get("position"),
                "orientation": item.get("orientation"),
                "real_pose_available": item.get("real_pose_available"),
            }
            for item in env.scene_manager.query_tool_poses(plan, fallback_to_spawn_pose=False)
        }
    except Exception as exc:
        return {"error": repr(exc)}


def _parse_visual_attachment_events(log_path: str | None) -> list[dict[str, Any]]:
    if not log_path:
        return []
    prefix = "SIM_TO_REAL_VISUAL_ATTACHMENT_EVENT "
    events = []
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if prefix not in line:
                    continue
                events.append(json.loads(line.split(prefix, 1)[1].strip()))
    except Exception:
        return []
    return events


def _make_env(args: argparse.Namespace) -> GazeboRLEnv:
    config = GazeboRLEnvConfig(
        headless=False,
        gui_final=True,
        post_episode_hold_sec=0,
        timeout_sec=int(args.timeout_sec),
        reset_mode="scene",
        num_tools=len(REQUESTED_TOOLS),
        tool_classes=list(REQUESTED_TOOLS),
        seed=int(args.seed),
        training_motion_mode=args.motion_mode,
    )
    return GazeboRLEnv(config)


def run_demo(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    run_dir = LOG_ROOT / f"run_{_timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    plan = _build_fixed_spawn_plan()
    env = _make_env(args)
    completed_tools: list[str] = []
    per_tool: list[dict[str, Any]] = []
    failure_stage = None

    result: dict[str, Any] = {
        "requested_order": REQUESTED_TOOLS,
        "completed_tools": completed_tools,
        "source_poses": {tool: SOURCE_POSES[tool] for tool in REQUESTED_TOOLS},
        "target_poses": {tool: PLACE_TARGETS[tool] for tool in REQUESTED_TOOLS},
        "attachment_method": "SetEntityPose follow loop at 30 Hz using TF(world, rg6_grasp_frame) x tool_in_gripper offset",
        "per_tool": per_tool,
        "run_dir": str(run_dir),
        "result_path": str(result_path),
    }

    try:
        env._start_bringup()
        spawn_results = _spawn_fixed_tools(plan)
        env.spawn_plan = plan
        env.current_tools = _tools_from_plan(plan)
        result["spawn_results"] = spawn_results

        for index, tool_class in enumerate(REQUESTED_TOOLS, start=1):
            label = f"[{index}/3]"
            print(f"{label} Selecting {tool_class}", flush=True)
            selected_tool = _tool_by_class(env.current_tools, tool_class)
            print(f"{label} Approaching {tool_class}", flush=True)
            print(f"{label} Closing gripper", flush=True)
            print(f"{label} Attaching {tool_class}", flush=True)
            print(f"{label} Lifting {tool_class}", flush=True)
            print(f"{label} Transporting {tool_class}", flush=True)
            motion_started = time.monotonic()
            motion_result = env.motion_bridge.execute(
                _selected_tool_for_motion(selected_tool),
                _grasp_action(tool_class),
                place_pose=PLACE_TARGETS[tool_class],
                visual_attachment_mode=True,
                verify_tool_motion=False,
            )
            duration = time.monotonic() - motion_started
            print(f"{label} Opening gripper", flush=True)
            print(f"{label} Detaching {tool_class}", flush=True)
            tool_record = {
                "tool": tool_class,
                "success": bool(motion_result.success),
                "duration_s": duration,
                "motion_result": GazeboMotionBridge.to_dict(motion_result),
                "visual_attachment_events": _parse_visual_attachment_events(motion_result.metrics_log_path),
            }
            per_tool.append(tool_record)
            if not motion_result.success:
                failure_stage = f"{tool_class}_motion"
                print(f"{label} {tool_class.capitalize()} failed", flush=True)
                break
            completed_tools.append(tool_class)
            try:
                env.current_tools = env.scene_manager.query_tool_poses(plan, fallback_to_spawn_pose=True)
            except Exception:
                env.current_tools = _tools_from_plan(plan)
            print(f"{label} {tool_class.capitalize()} placed", flush=True)
            time.sleep(float(args.between_tool_pause_sec))

        result["final_tool_poses"] = _query_final_poses(env, plan)
        result["failure_stage"] = failure_stage
        result["success"] = completed_tools == REQUESTED_TOOLS and failure_stage is None
        result["total_duration_s"] = time.monotonic() - started
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

        if result["success"]:
            print("MULTI-TOOL DEMO COMPLETE", flush=True)
            print("Order: screwdriver -> hammer -> wrench", flush=True)
        print(f"Result JSON: {result_path}", flush=True)
        hold_sec = float(args.final_hold_sec)
        if hold_sec > 0:
            print(f"Holding Gazebo GUI for {hold_sec:.1f} seconds", flush=True)
            time.sleep(hold_sec)
        return result
    except KeyboardInterrupt:
        result["failure_stage"] = "keyboard_interrupt"
        result["success"] = False
        result["total_duration_s"] = time.monotonic() - started
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        raise
    except Exception as exc:
        result["failure_stage"] = failure_stage or "exception"
        result["exception"] = repr(exc)
        result["success"] = False
        result["total_duration_s"] = time.monotonic() - started
        result["final_tool_poses"] = _query_final_poses(env, plan)
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        print(f"MULTI-TOOL DEMO FAILED: {exc}", flush=True)
        print(f"Result JSON: {result_path}", flush=True)
        raise
    finally:
        if args.close_on_exit:
            env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fixed-order Gazebo visual pick-place demo for MAiRA 7M + RG6.")
    parser.add_argument("--timeout-sec", type=int, default=int(os.environ.get("MAIRA_MULTI_TOOL_TIMEOUT_SEC", "420")))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--motion-mode", choices=["full", "short"], default="full")
    parser.add_argument(
        "--final-hold-sec",
        type=float,
        default=float(os.environ.get("MAIRA_MULTI_TOOL_FINAL_HOLD_SEC", "600")),
    )
    parser.add_argument("--between-tool-pause-sec", type=float, default=1.0)
    parser.add_argument("--close-on-exit", action="store_true")
    args, _ros_args = parser.parse_known_args()
    return args


def main() -> int:
    args = parse_args()
    result = run_demo(args)
    return 0 if result.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
