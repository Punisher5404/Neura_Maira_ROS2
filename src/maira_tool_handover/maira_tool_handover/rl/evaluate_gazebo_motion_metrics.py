from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from maira_tool_handover.rl.evaluation_metrics import write_episode_csv, write_report_txt, write_summary_json
from maira_tool_handover.rl.gazebo_metric_adapter import build_recorder_from_events, extract_completed_metrics_from_log
from maira_tool_handover.rl.rl_config import LOG_DIR, ensure_rl_dirs


DEFAULT_SUMMARY_JSON = LOG_DIR / "gazebo_motion_metrics_summary.json"
DEFAULT_EPISODES_CSV = LOG_DIR / "gazebo_motion_metrics_episodes.csv"
DEFAULT_REPORT_TXT = LOG_DIR / "gazebo_motion_metrics_report.txt"
ROS_LOG_ROOT = Path("/home/zaryab_khan/.ros/log")
METRIC_PREFIX = "SIM_TO_REAL_METRIC_EVENT "


def find_latest_metric_log() -> Path | None:
    candidates = []
    for path in ROS_LOG_ROOT.rglob("*.log"):
        try:
            if METRIC_PREFIX in path.read_text(encoding="utf-8", errors="replace"):
                candidates.append(path)
        except OSError:
            continue
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.stat().st_mtime)


def parse_log(path: Path) -> dict:
    metrics = extract_completed_metrics_from_log(path)
    if metrics is None:
        recorder = build_recorder_from_events(path)
        if recorder is None:
            raise RuntimeError(f"No SIM_TO_REAL_METRIC_EVENT records found in {path}")
        metrics = recorder.compute_metrics()
    return {
        "log_path": str(path),
        "source": "gazebo_real",
        "metrics": metrics,
    }


def metrics_to_episode_row(parsed: dict) -> dict:
    metrics = parsed["metrics"]
    tracking = metrics.get("tracking_error", {})
    smoothness = metrics.get("smoothness", {})
    return {
        "episode_index": 0,
        "source": parsed["source"],
        "success": metrics.get("success"),
        "joint_cost": metrics.get("joint_cost"),
        "joint_cost_squared": metrics.get("joint_cost_squared"),
        "makespan": metrics.get("makespan"),
        "task_completion_time": metrics.get("task_completion_time"),
        "tcp_path_length": metrics.get("tcp_path_length"),
        "mean_position_error_m": tracking.get("mean_position_error_m"),
        "max_position_error_m": tracking.get("max_position_error_m"),
        "final_position_error_m": tracking.get("final_position_error_m"),
        "mean_orientation_error_rad": tracking.get("mean_orientation_error_rad"),
        "max_orientation_error_rad": tracking.get("max_orientation_error_rad"),
        "final_orientation_error_rad": tracking.get("final_orientation_error_rad"),
        "mean_joint_delta": smoothness.get("mean_joint_delta"),
        "max_joint_delta": smoothness.get("max_joint_delta"),
        "cumulative_joint_velocity_change": smoothness.get("cumulative_joint_velocity_change"),
        "jerk_proxy": smoothness.get("jerk_proxy"),
        "operational_latency_s": metrics.get("operational_latency_s"),
        "force_available": metrics.get("force_available"),
        "sample_count": metrics.get("sample_count"),
    }


def write_outputs(parsed: dict, save_json_flag: bool, save_csv_flag: bool):
    ensure_rl_dirs()
    if save_json_flag:
        write_summary_json(DEFAULT_SUMMARY_JSON, parsed)
    if save_csv_flag:
        write_episode_csv(DEFAULT_EPISODES_CSV, [metrics_to_episode_row(parsed)])
    metrics = parsed["metrics"]
    tracking = metrics.get("tracking_error", {})
    smoothness = metrics.get("smoothness", {})
    lines = [
        f"log_path={parsed['log_path']}",
        f"success={metrics.get('success')}",
        f"joint_cost={metrics.get('joint_cost')}",
        f"joint_cost_squared={metrics.get('joint_cost_squared')}",
        f"makespan={metrics.get('makespan')}",
        f"tcp_path_length={metrics.get('tcp_path_length')}",
        f"task_completion_time={metrics.get('task_completion_time')}",
        f"mean_position_error_m={tracking.get('mean_position_error_m')}",
        f"max_position_error_m={tracking.get('max_position_error_m')}",
        f"final_position_error_m={tracking.get('final_position_error_m')}",
        f"mean_orientation_error_rad={tracking.get('mean_orientation_error_rad')}",
        f"max_orientation_error_rad={tracking.get('max_orientation_error_rad')}",
        f"final_orientation_error_rad={tracking.get('final_orientation_error_rad')}",
        f"mean_joint_delta={smoothness.get('mean_joint_delta')}",
        f"max_joint_delta={smoothness.get('max_joint_delta')}",
        f"cumulative_joint_velocity_change={smoothness.get('cumulative_joint_velocity_change')}",
        f"jerk_proxy={smoothness.get('jerk_proxy')}",
        f"operational_latency_s={metrics.get('operational_latency_s')}",
        f"force_available={metrics.get('force_available')}",
        f"cumulative_force={metrics.get('cumulative_force')}",
        f"phase_timings={json.dumps(metrics.get('phase_timings', []), sort_keys=True)}",
    ]
    write_report_txt(
        DEFAULT_REPORT_TXT,
        [("Gazebo Motion Metrics", lines)],
    )


def run_live_episode(gui: bool, visual_verify: bool):
    env = os.environ.copy()
    env["MAIRA_GZ_GUI"] = "1" if gui else "0"
    env["MAIRA_VISUAL_VERIFY"] = "1" if visual_verify else "0"
    subprocess.run(
        [
            "bash",
            "-lc",
            "cd /home/zaryab_khan/maira_ws && "
            "source /opt/ros/jazzy/setup.bash && "
            "source install/setup.bash && "
            "ros2 launch maira_tool_handover sim_to_real_motion_sequence_demo.launch.py",
        ],
        check=True,
        env=env,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parse-log", type=str)
    parser.add_argument("--parse-latest", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--gui-final", action="store_true")
    parser.add_argument("--save-json", action="store_true")
    parser.add_argument("--save-csv", action="store_true")
    args = parser.parse_args()

    if args.live:
        for _ in range(args.episodes):
            run_live_episode(gui=args.gui_final, visual_verify=args.gui_final)

    log_path = None
    if args.parse_log:
        log_path = Path(args.parse_log)
    elif args.parse_latest or args.live:
        log_path = find_latest_metric_log()
    if log_path is None:
        raise RuntimeError("No log path provided and no latest metric log found")

    parsed = parse_log(log_path)
    write_outputs(parsed, args.save_json, args.save_csv)
    print(f"log_path={parsed['log_path']}")
    print(f"metrics={json.dumps(parsed['metrics'], sort_keys=True)}")
    print(f"summary_json={DEFAULT_SUMMARY_JSON if args.save_json else 'not_saved'}")
    print(f"episodes_csv={DEFAULT_EPISODES_CSV if args.save_csv else 'not_saved'}")
    print(f"report_txt={DEFAULT_REPORT_TXT}")


if __name__ == "__main__":
    main()
