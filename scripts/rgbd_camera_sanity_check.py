#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import asdict

import rclpy

from rgbd_iteration_common import EVIDENCE_DIR, RgbdIterationNode, ensure_evidence_dir, save_json_and_text


def main() -> int:
    ensure_evidence_dir()
    rclpy.init()
    node = RgbdIterationNode()
    summary = {
        "rgb_topic_ok": False,
        "depth_topic_ok": False,
        "point_cloud_topic_ok": False,
        "camera_info_ok": False,
        "depth_values_usable": False,
        "final_result": "failure",
        "exact_blocker_if_failed": "",
    }
    try:
        node.wait_for_camera()
        evidence = asdict(node.collect_camera_evidence("stage_a"))
        summary.update(evidence)
        summary["final_result"] = "success" if evidence["depth_values_usable"] else "depth_unusable"
        if not evidence["depth_values_usable"]:
            summary["exact_blocker_if_failed"] = "Depth topic exists but valid depth samples were not usable."
        return_code = 0 if summary["final_result"] == "success" else 1
    except Exception as exc:
        summary["exact_blocker_if_failed"] = str(exc)
        return_code = 1
    finally:
        save_json_and_text(
            EVIDENCE_DIR / "stage_a_camera_summary.json",
            EVIDENCE_DIR / "stage_a_camera_summary.txt",
            "Stage A Camera Summary",
            summary,
        )
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
