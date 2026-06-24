from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

from maira_tool_handover.rl.evaluation_metrics import write_episode_csv, write_report_txt, write_summary_json
from maira_tool_handover.rl.gazebo_episode_runner import GazeboEpisodeConfig, run_motion_only_episode
from maira_tool_handover.rl.gazebo_policy_bridge import resolve_gazebo_policy_selection
from maira_tool_handover.rl.rl_config import LOG_DIR, ensure_rl_dirs


GAZEBO_EPOCH_ROOT = LOG_DIR / "gazebo_epochs"
LATEST_GAZEBO_SUMMARY = GAZEBO_EPOCH_ROOT / "latest_gazebo_epoch_summary.json"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--mode", choices=["motion_only_gazebo", "physics_grasp_gazebo"], default="motion_only_gazebo")
    parser.add_argument("--ordering-policy", default="ordering_rl_best")
    parser.add_argument("--grasp-policy", default="heuristic_alignment")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--gui-final", action="store_true")
    parser.add_argument("--timeout-sec", type=int, default=240)
    parser.add_argument("--reset-mode", choices=["relaunch", "world_reset"], default="relaunch")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--save-json", action="store_true")
    parser.add_argument("--save-csv", action="store_true")
    parser.add_argument("--compare-baselines", action="store_true")
    parser.add_argument("--stop-on-fail", action="store_true")
    parser.add_argument("--keep-logs", action="store_true")
    return parser.parse_args()


def metric_or_none(record: dict, key: str):
    metrics = record.get("metrics") or {}
    return metrics.get(key)


def tracking_metric_or_none(record: dict, key: str):
    metrics = record.get("metrics") or {}
    tracking = metrics.get("tracking_error") or {}
    return tracking.get(key)


def smoothness_metric_or_none(record: dict, key: str):
    metrics = record.get("metrics") or {}
    smoothness = metrics.get("smoothness") or {}
    return smoothness.get(key)


def to_episode_csv_row(record: dict) -> dict:
    return {
        "episode_index": record["episode_index"],
        "episode_mode": record["episode_mode"],
        "ordering_policy": record["ordering_policy"],
        "grasp_policy": record["grasp_policy"],
        "success": record["success"],
        "failure_reason": record["failure_reason"],
        "joint_cost": metric_or_none(record, "joint_cost"),
        "joint_cost_squared": metric_or_none(record, "joint_cost_squared"),
        "makespan": metric_or_none(record, "makespan"),
        "task_completion_time": metric_or_none(record, "task_completion_time"),
        "tcp_path_length": metric_or_none(record, "tcp_path_length"),
        "final_position_error_m": tracking_metric_or_none(record, "final_position_error_m"),
        "final_orientation_error_rad": tracking_metric_or_none(record, "final_orientation_error_rad"),
        "mean_position_error_m": tracking_metric_or_none(record, "mean_position_error_m"),
        "max_position_error_m": tracking_metric_or_none(record, "max_position_error_m"),
        "mean_orientation_error_rad": tracking_metric_or_none(record, "mean_orientation_error_rad"),
        "max_orientation_error_rad": tracking_metric_or_none(record, "max_orientation_error_rad"),
        "mean_joint_delta": smoothness_metric_or_none(record, "mean_joint_delta"),
        "max_joint_delta": smoothness_metric_or_none(record, "max_joint_delta"),
        "cumulative_joint_velocity_change": smoothness_metric_or_none(record, "cumulative_joint_velocity_change"),
        "jerk_proxy": smoothness_metric_or_none(record, "jerk_proxy"),
        "operational_latency_s": metric_or_none(record, "operational_latency_s"),
        "force_available": metric_or_none(record, "force_available"),
    }


def safe_mean(values):
    values = [value for value in values if value is not None]
    return float(statistics.fmean(values)) if values else None


def aggregate_results(records: list[dict], args) -> dict:
    success_count = sum(1 for record in records if record["success"])
    failures = {}
    for record in records:
        reason = record["failure_reason"] or "none"
        failures[reason] = failures.get(reason, 0) + 1
    return {
        "source": "gazebo_real",
        "episode_mode": args.mode,
        "ordering_policy": args.ordering_policy,
        "grasp_policy": args.grasp_policy,
        "episodes_attempted": len(records),
        "episodes_completed": success_count,
        "completion_rate": (success_count / len(records)) if records else 0.0,
        "average_joint_cost": safe_mean([metric_or_none(r, "joint_cost") for r in records]),
        "average_joint_cost_squared": safe_mean([metric_or_none(r, "joint_cost_squared") for r in records]),
        "average_makespan": safe_mean([metric_or_none(r, "makespan") for r in records]),
        "average_task_completion_time": safe_mean([metric_or_none(r, "task_completion_time") for r in records]),
        "average_tcp_path_length": safe_mean([metric_or_none(r, "tcp_path_length") for r in records]),
        "average_final_position_error_m": safe_mean([tracking_metric_or_none(r, "final_position_error_m") for r in records]),
        "average_final_orientation_error_rad": safe_mean([tracking_metric_or_none(r, "final_orientation_error_rad") for r in records]),
        "average_mean_position_error_m": safe_mean([tracking_metric_or_none(r, "mean_position_error_m") for r in records]),
        "average_max_position_error_m": safe_mean([tracking_metric_or_none(r, "max_position_error_m") for r in records]),
        "average_mean_orientation_error_rad": safe_mean([tracking_metric_or_none(r, "mean_orientation_error_rad") for r in records]),
        "average_max_orientation_error_rad": safe_mean([tracking_metric_or_none(r, "max_orientation_error_rad") for r in records]),
        "average_mean_joint_delta": safe_mean([smoothness_metric_or_none(r, "mean_joint_delta") for r in records]),
        "average_max_joint_delta": safe_mean([smoothness_metric_or_none(r, "max_joint_delta") for r in records]),
        "average_cumulative_joint_velocity_change": safe_mean([smoothness_metric_or_none(r, "cumulative_joint_velocity_change") for r in records]),
        "average_jerk_proxy": safe_mean([smoothness_metric_or_none(r, "jerk_proxy") for r in records]),
        "average_operational_latency_s": safe_mean([metric_or_none(r, "operational_latency_s") for r in records]),
        "force_contact_status": "unavailable",
        "failure_reasons": failures,
        "compare_baselines_requested": args.compare_baselines,
        "baseline_comparison_implemented": False,
        "notes": [
            "Gazebo epoch runner currently supports one-object motion_only_gazebo episodes.",
            "physics_grasp_gazebo is not implemented yet.",
            "Multi-object Gazebo ordering is not implemented yet.",
            "Ordering policy selection is recorded, but does not yet drive a multi-object Gazebo task order.",
        ],
    }


def write_run_outputs(run_dir: Path, records: list[dict], aggregate: dict, args):
    for record in records:
        write_summary_json(run_dir / f"episode_{record['episode_index']:04d}_summary.json", record)
    if args.save_csv:
        write_episode_csv(run_dir / "gazebo_epoch_metrics.csv", [to_episode_csv_row(record) for record in records])
    if args.save_json:
        write_summary_json(run_dir / "gazebo_epoch_summary.json", aggregate)
        write_summary_json(LATEST_GAZEBO_SUMMARY, aggregate)
    lines = [
        f"episode_mode={aggregate['episode_mode']}",
        f"ordering_policy={aggregate['ordering_policy']}",
        f"grasp_policy={aggregate['grasp_policy']}",
        f"episodes_attempted={aggregate['episodes_attempted']}",
        f"episodes_completed={aggregate['episodes_completed']}",
        f"completion_rate={aggregate['completion_rate']}",
        f"average_joint_cost={aggregate['average_joint_cost']}",
        f"average_makespan={aggregate['average_makespan']}",
        f"average_task_completion_time={aggregate['average_task_completion_time']}",
        f"average_tcp_path_length={aggregate['average_tcp_path_length']}",
        f"average_final_position_error_m={aggregate['average_final_position_error_m']}",
        f"average_final_orientation_error_rad={aggregate['average_final_orientation_error_rad']}",
        f"average_mean_joint_delta={aggregate['average_mean_joint_delta']}",
        f"average_max_joint_delta={aggregate['average_max_joint_delta']}",
        f"average_jerk_proxy={aggregate['average_jerk_proxy']}",
        f"average_operational_latency_s={aggregate['average_operational_latency_s']}",
        f"force_contact_status={aggregate['force_contact_status']}",
        f"failure_reasons={json.dumps(aggregate['failure_reasons'], sort_keys=True)}",
    ]
    write_report_txt(run_dir / "gazebo_epoch_report.md", [("Gazebo Epoch Report", lines)])


def main():
    args = parse_args()
    ensure_rl_dirs()
    GAZEBO_EPOCH_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = GAZEBO_EPOCH_ROOT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.mode != "motion_only_gazebo":
        raise RuntimeError("physics_grasp_gazebo is not implemented yet. Use --mode motion_only_gazebo.")
    if args.reset_mode != "relaunch":
        raise RuntimeError("Only --reset-mode relaunch is implemented in the Gazebo epoch runner.")

    policy = resolve_gazebo_policy_selection(args.mode, args.ordering_policy, args.grasp_policy)
    records = []
    for episode_index in range(1, args.episodes + 1):
        config = GazeboEpisodeConfig(
            episode_index=episode_index,
            mode=args.mode,
            headless=args.headless and not args.gui_final,
            gui_final=args.gui_final,
            timeout_sec=args.timeout_sec,
            reset_mode=args.reset_mode,
            seed=args.seed + episode_index,
            pickup_pose=(0.804, -0.001, 0.368),
            place_pose=(0.300, 0.780, 0.360),
            policy=policy,
        )
        record = run_motion_only_episode(config)
        records.append(record)
        print(
            json.dumps(
                {
                    "episode_index": episode_index,
                    "success": record["success"],
                    "failure_reason": record["failure_reason"],
                    "log_path": record["metrics_log_path"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if args.stop_on_fail and not record["success"]:
            break

    aggregate = aggregate_results(records, args)
    write_run_outputs(run_dir, records, aggregate, args)
    print(f"run_dir={run_dir}")
    print(f"episodes_attempted={aggregate['episodes_attempted']}")
    print(f"episodes_completed={aggregate['episodes_completed']}")
    print(f"completion_rate={aggregate['completion_rate']}")
    print(f"latest_summary={LATEST_GAZEBO_SUMMARY if args.save_json else 'not_saved'}")


if __name__ == "__main__":
    main()
