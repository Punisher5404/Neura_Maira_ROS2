from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from maira_tool_handover.rl.gazebo_motion_bridge import GazeboMotionBridge, TOOL_GRASP_CONFIG
from maira_tool_handover.rl.gazebo_rl_env import GazeboRLEnv, GazeboRLEnvConfig
from maira_tool_handover.rl.gazebo_tool_scene_manager import SpawnedTool, TOOL_CLASS_CONFIG


POLICY_ROOT = Path("/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/policies")
DEBUG_LOG_ROOT = Path("/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/rl/logs/pick_place_debug")


def file_digest(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    stat = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "sha256": digest,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def checkpoint_snapshot() -> dict[str, dict[str, object]]:
    names = [
        "gazebo_ordering_v2_latest.zip",
        "gazebo_ordering_v2_best.zip",
        "gazebo_grasp_sac_latest.zip",
        "gazebo_grasp_sac_best.zip",
        "gazebo_ordering_v2_training_state.json",
        "gazebo_grasp_training_state.json",
        "gazebo_environment_training_state.json",
    ]
    return {name: file_digest(POLICY_ROOT / name) for name in names}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool-class", default="hammer")
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--close-fraction", type=float, default=None)
    parser.add_argument("--x", type=float, default=0.64)
    parser.add_argument("--y", type=float, default=-0.02)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--hold-sec", type=int, default=15)
    args = parser.parse_args(argv)

    run_dir = DEBUG_LOG_ROOT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    before = checkpoint_snapshot()
    config = GazeboRLEnvConfig(
        headless=not args.gui,
        gui_final=bool(args.gui),
        post_episode_hold_sec=int(args.hold_sec),
        timeout_sec=300,
        reset_mode="relaunch",
        num_tools=1,
        tool_classes=[args.tool_class],
        seed=int(args.seed),
        training_motion_mode="full",
    )
    env = GazeboRLEnv(config)
    result_payload: dict[str, object] = {"run_dir": str(run_dir), "before_checkpoints": before}
    try:
        env._start_bringup()
        tool_cfg = TOOL_CLASS_CONFIG[args.tool_class]
        offset_x, offset_y = tool_cfg.get("spawn_center_offset", (0.0, 0.0))
        origin_x = float(args.x) - offset_x
        origin_y = float(args.y) - offset_y
        plan = [
            SpawnedTool(
                name=f"tool_{args.tool_class}_debug_0",
                tool_class=args.tool_class,
                x=origin_x,
                y=origin_y,
                z=float(tool_cfg["z_spawn"]),
                yaw=float(args.yaw),
                sdf_path=str(env.scene_manager.model_path_for(args.tool_class)),
                difficulty=float(tool_cfg["difficulty"]),
                risk=float(tool_cfg["risk"]),
            )
        ]
        spawn_results = env.scene_manager.spawn_tools(plan)
        tools = env.scene_manager.wait_for_tool_poses(plan, timeout_sec=30.0)
        selected_tool = tools[0]
        close_fraction = (
            float(args.close_fraction)
            if args.close_fraction is not None
            else float(TOOL_GRASP_CONFIG.get(args.tool_class, {}).get("default_close_fraction", 0.82))
        )
        fixed_action = [0.0, 0.0, 0.0, 0.0, close_fraction]
        motion_bridge = GazeboMotionBridge(timeout_sec=300, training_motion_mode="full")
        motion_result = motion_bridge.execute(selected_tool, fixed_action)
        final_tool_pose = env.scene_manager.query_tool_poses(plan, fallback_to_spawn_pose=False)
        result_payload.update(
            {
                "spawn_plan": [tool.__dict__ for tool in plan],
                "requested_center_pose": {"x": float(args.x), "y": float(args.y), "yaw": float(args.yaw)},
                "spawn_results": spawn_results,
                "initial_tools": tools,
                "selected_tool": selected_tool,
                "fixed_action": fixed_action,
                "motion_result": GazeboMotionBridge.to_dict(motion_result),
                "final_tool_pose": final_tool_pose,
            }
        )
    finally:
        env.close()
        after = checkpoint_snapshot()
        result_payload["after_checkpoints"] = after
        result_payload["checkpoint_unchanged"] = before == after
        (run_dir / "debug_result.json").write_text(json.dumps(result_payload, indent=2, sort_keys=True))
        print(json.dumps(result_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
