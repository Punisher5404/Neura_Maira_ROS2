#!/usr/bin/env python3
from __future__ import annotations

import numpy as np
import rclpy

from path_planning_core import TOPDOWN_Z_AXIS, ArmKinematics, classify_pose_solution
from rgbd_iteration_common import (
    EVIDENCE_DIR,
    GENERATED_URDF,
    OPEN_VALUE,
    POSE_REACHED_TOL,
    RgbdIterationNode,
    ensure_evidence_dir,
    run_motion_stage,
    save_json_and_text,
)


OBSERVATION_TARGET = np.array([0.46, 0.0, 0.98], dtype=float)
OBSERVATION_X_AXIS = np.array([1.0, 0.0, 0.0], dtype=float)


def main() -> int:
    ensure_evidence_dir()
    kinematics = ArmKinematics(GENERATED_URDF)
    rclpy.init()
    node = RgbdIterationNode()
    summary = {
        "observation_pose_commanded": [float(v) for v in OBSERVATION_TARGET],
        "observation_pose_achieved": None,
        "observation_pose_error": None,
        "observation_joint_reached": False,
        "rgb_topic_ok": False,
        "depth_topic_ok": False,
        "final_result": "failure",
        "exact_blocker_if_failed": "",
    }
    try:
        node.wait_for_camera()
        node.wait_for_motion_ready()
        camera = node.collect_camera_evidence("stage_b_initial")
        summary["rgb_topic_ok"] = camera.rgb_topic_ok
        summary["depth_topic_ok"] = camera.depth_topic_ok

        node.publish_gripper(OPEN_VALUE)
        node.spin_for(1.0)

        solution = kinematics.solve_pose(
            OBSERVATION_TARGET,
            OBSERVATION_X_AXIS,
            TOPDOWN_Z_AXIS,
            node.current_joint_positions(),
        )
        reachable, reasons = classify_pose_solution(solution, OBSERVATION_TARGET)
        summary["observation_plan_reachable"] = reachable
        summary["observation_plan_reasons"] = reasons
        summary["observation_plan_fk"] = solution["transform"][:3, 3].tolist()
        if not reachable:
            raise RuntimeError(f"Observation pose failed reachability checks: {reasons}")

        result = run_motion_stage(node, kinematics, "stage_b_observation", solution, OBSERVATION_TARGET, 6.0, 1.2)
        summary["observation_action"] = result["action"]
        summary["observation_pose_achieved"] = result["achieved_pose"]
        summary["observation_pose_error"] = result["achieved_pose_error"]
        summary["observation_joint_reached"] = result["joint_reached"]
        summary["observation_joint_targets"] = result["target_joints"]
        summary["wrist_image"] = result["rgb_image"]
        summary["overview_image"] = result["overview_image"]
        summary["depth"] = result["depth"]
        summary["final_result"] = (
            "success"
            if result["joint_reached"] and result["achieved_pose_error"] <= POSE_REACHED_TOL
            else "observation_pose_not_stable"
        )
        if summary["final_result"] != "success":
            summary["exact_blocker_if_failed"] = (
                "Observation move executed but did not converge within joint/pose tolerance."
            )
        return_code = 0 if summary["final_result"] == "success" else 1
    except Exception as exc:
        summary["exact_blocker_if_failed"] = str(exc)
        return_code = 1
    finally:
        save_json_and_text(
            EVIDENCE_DIR / "stage_b_observation_summary.json",
            EVIDENCE_DIR / "stage_b_observation_summary.txt",
            "Stage B Observation Summary",
            summary,
        )
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
