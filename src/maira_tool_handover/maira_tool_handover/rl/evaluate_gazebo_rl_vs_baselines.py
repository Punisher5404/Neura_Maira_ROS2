from __future__ import annotations

import argparse
import json
from pathlib import Path

from maira_tool_handover.rl.evaluation_metrics import write_report_txt, write_summary_json
from maira_tool_handover.rl.evaluate_gazebo_motion_metrics import parse_log
from maira_tool_handover.rl.rl_config import LOG_DIR, ensure_rl_dirs


DEFAULT_OUTPUT = LOG_DIR / "gazebo_rl_vs_baselines_summary.json"
DEFAULT_REPORT = LOG_DIR / "gazebo_rl_vs_baselines_report.txt"

RELIABLE_GAZEBO_OBJECTS = {
    "hammer": {
        "pickup_pose": {"x": 0.804, "y": -0.001, "z": 0.368},
        "status": "reliable",
    }
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parse-log", type=str, required=True)
    parser.add_argument("--policy", type=str, default="fixed_motion_sequence")
    parser.add_argument("--baseline", type=str, default="fixed_motion_sequence")
    parser.add_argument("--object", type=str, default="hammer")
    parser.add_argument("--save-json", action="store_true")
    args = parser.parse_args()

    ensure_rl_dirs()
    parsed = parse_log(Path(args.parse_log))
    object_info = RELIABLE_GAZEBO_OBJECTS.get(args.object)
    summary = {
        "source": "gazebo_real",
        "bridge_status": "partial_one_object_only",
        "object": args.object,
        "object_info": object_info,
        "policy": args.policy,
        "baseline": args.baseline,
        "ordering_rl_connected": False,
        "baselines_connected": args.baseline == "fixed_motion_sequence",
        "multi_object_ready": False,
        "remaining_work": [
            "Parameterize pickup poses through the sim-to-real node or launch.",
            "Add reliable Gazebo pickup poses for screwdriver, screw, wrench, and plier.",
            "Connect ordering RL decisions to multi-object episode execution.",
        ],
        "metrics": parsed["metrics"],
    }
    if args.save_json:
        write_summary_json(DEFAULT_OUTPUT, summary)
    write_report_txt(
        DEFAULT_REPORT,
        [
            (
                "Gazebo RL vs Baselines Bridge",
                [
                    f"source={summary['source']}",
                    f"bridge_status={summary['bridge_status']}",
                    f"object={summary['object']}",
                    f"policy={summary['policy']}",
                    f"baseline={summary['baseline']}",
                    f"ordering_rl_connected={summary['ordering_rl_connected']}",
                    f"baselines_connected={summary['baselines_connected']}",
                    f"multi_object_ready={summary['multi_object_ready']}",
                    f"metrics={json.dumps(summary['metrics'], sort_keys=True)}",
                ],
            )
        ],
    )
    print(f"summary_json={DEFAULT_OUTPUT if args.save_json else 'not_saved'}")
    print(f"report_txt={DEFAULT_REPORT}")
    print(f"bridge_status={summary['bridge_status']}")
    print(f"ordering_rl_connected={summary['ordering_rl_connected']}")
    print(f"baselines_connected={summary['baselines_connected']}")


if __name__ == "__main__":
    main()
