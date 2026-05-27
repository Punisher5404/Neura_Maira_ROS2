#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import rclpy

from path_planning_core import (
    TABLE_TOP_Z,
    TOPDOWN_Z_AXIS,
    ArmKinematics,
    ObjectTargetRequest,
    classify_pose_solution,
    generate_object_motion_targets,
)
from rgbd_iteration_common import (
    CLOSE_VALUE,
    EVIDENCE_DIR,
    GENERATED_URDF,
    OPEN_VALUE,
    POSE_REACHED_TOL,
    RgbdIterationNode,
    TOOL_CENTER_Z,
    choose_pick_yaw_deg,
    ensure_evidence_dir,
    pick_lift_metrics,
    record_final_summary,
    run_motion_stage,
    sample_tool_pose,
    save_json_and_text,
)


OBSERVATION_TARGET = np.array([0.46, 0.0, 0.98], dtype=float)
OBSERVATION_X_AXIS = np.array([1.0, 0.0, 0.0], dtype=float)
PREGRASP_HEIGHT = 0.11
DESCEND_HEIGHT = 0.0
RETREAT_HEIGHT = 0.17


def build_request(center: np.ndarray, yaw_deg: float) -> ObjectTargetRequest:
    return ObjectTargetRequest(
        object_name="screwdriver_grasp_green",
        object_center=(float(center[0]), float(center[1]), float(center[2])),
        yaw_deg=yaw_deg,
        approach_height=PREGRASP_HEIGHT,
        grasp_height=DESCEND_HEIGHT,
        retreat_height=RETREAT_HEIGHT,
        table_top_z=TABLE_TOP_Z,
        min_table_clearance=0.015,
    )


def solve_targets(kinematics: ArmKinematics, seed: np.ndarray, request: ObjectTargetRequest) -> tuple[dict, dict]:
    generated = generate_object_motion_targets(request)
    solved: dict[str, dict] = {}
    solve_seed = seed.copy()
    for name in ("pregrasp", "descend", "retreat"):
        target = generated[name]
        target_position = np.array(target.position, dtype=float)
        solution = kinematics.solve_pose(
            target_position,
            np.array(target.desired_x_axis, dtype=float),
            np.array(target.desired_z_axis, dtype=float),
            solve_seed,
        )
        reachable, reasons = classify_pose_solution(solution, target_position)
        if name == "descend":
            reasons = [reason for reason in reasons if reason != "target_z_too_close_to_table"]
            reachable = len(reasons) == 0
        solved[name] = {
            "target_position": target_position,
            "solution": solution,
            "reachable": reachable,
            "reasons": reasons,
        }
        solve_seed = solution["joints"].copy()
    return generated, solved


def main() -> int:
    ensure_evidence_dir()
    kinematics = ArmKinematics(GENERATED_URDF)
    rclpy.init()
    node = RgbdIterationNode()
    summary = {
        "target_source_used": "gazebo_live_entity_pose",
        "target_point": None,
        "pregrasp_success": False,
        "descend_success": False,
        "close_sent": False,
        "retreat_success": False,
        "lift_success": False,
        "detection_used_for_grasp": False,
        "detected_label": "",
        "detected_score": 0.0,
        "final_result": "failure",
        "exact_blocker_if_failed": "",
    }
    try:
        node.wait_for_camera()
        node.wait_for_motion_ready()
        node.publish_gripper(OPEN_VALUE)
        node.spin_for(1.0)

        observation_solution = kinematics.solve_pose(
            OBSERVATION_TARGET,
            OBSERVATION_X_AXIS,
            TOPDOWN_Z_AXIS,
            node.current_joint_positions(),
        )
        observation_reachable, observation_reasons = classify_pose_solution(observation_solution, OBSERVATION_TARGET)
        summary["observation_pose_reachable"] = observation_reachable
        summary["observation_pose_reasons"] = observation_reasons
        if not observation_reachable:
            raise RuntimeError(f"Observation pose failed reachability checks: {observation_reasons}")

        observation = run_motion_stage(
            node,
            kinematics,
            "stage_c_observation",
            observation_solution,
            OBSERVATION_TARGET,
            6.0,
            1.2,
        )
        summary["observation_pose_error"] = observation["achieved_pose_error"]
        summary["observation_joint_reached"] = observation["joint_reached"]
        if (not observation["joint_reached"]) or observation["achieved_pose_error"] > POSE_REACHED_TOL:
            raise RuntimeError("Observation pose was not stable enough for controlled grasp execution.")

        live_tool_before = sample_tool_pose()
        target_point = np.array(
            [
                float(live_tool_before["position"][0]),
                float(live_tool_before["position"][1]),
                TOOL_CENTER_Z,
            ],
            dtype=float,
        )
        summary["target_point"] = target_point.tolist()
        summary["live_tool_pose_before"] = live_tool_before

        yaw_deg = choose_pick_yaw_deg(live_tool_before["orientation_xyzw"])
        request = build_request(target_point, yaw_deg)
        generated, solved = solve_targets(kinematics, node.current_joint_positions(), request)
        summary["pick_request"] = asdict(request)
        summary["pick_targets"] = {name: asdict(target) for name, target in generated.items()}
        summary["pick_reachability"] = {name: payload["reasons"] for name, payload in solved.items()}
        for name, payload in solved.items():
            if not payload["reachable"]:
                raise RuntimeError(f"{name} target failed reachability checks: {payload['reasons']}")

        pregrasp = run_motion_stage(
            node,
            kinematics,
            "stage_c_pregrasp",
            solved["pregrasp"]["solution"],
            solved["pregrasp"]["target_position"],
            5.0,
            1.2,
        )
        summary["pregrasp"] = pregrasp
        summary["pregrasp_success"] = bool(pregrasp["joint_reached"] and pregrasp["achieved_pose_error"] <= POSE_REACHED_TOL)
        if not summary["pregrasp_success"]:
            raise RuntimeError("Pregrasp did not converge closely enough.")

        descend = run_motion_stage(
            node,
            kinematics,
            "stage_c_descend",
            solved["descend"]["solution"],
            solved["descend"]["target_position"],
            3.5,
            1.5,
        )
        summary["descend"] = descend
        summary["descend_success"] = bool(descend["joint_reached"] and descend["achieved_pose_error"] <= POSE_REACHED_TOL)
        if not summary["descend_success"]:
            raise RuntimeError("Descend did not converge closely enough.")

        node.publish_gripper(CLOSE_VALUE)
        node.spin_for(1.5)
        summary["close_sent"] = True
        summary["close_rg6_joint"] = node.current_rg6_joint()

        retreat = run_motion_stage(
            node,
            kinematics,
            "stage_c_retreat",
            solved["retreat"]["solution"],
            solved["retreat"]["target_position"],
            4.5,
            1.2,
        )
        summary["retreat"] = retreat
        summary["retreat_success"] = bool(retreat["joint_reached"] and retreat["achieved_pose_error"] <= POSE_REACHED_TOL)
        if not summary["retreat_success"]:
            raise RuntimeError("Retreat did not converge closely enough.")

        live_tool_after = sample_tool_pose()
        gripper_pose = kinematics.fk(node.current_joint_positions())
        lift = pick_lift_metrics(live_tool_before, live_tool_after, gripper_pose)
        summary["lift_validation"] = lift
        summary["lift_success"] = bool(lift["pick_succeeded"])
        summary["final_result"] = "success" if summary["lift_success"] else "grasp_attempt_failed_no_lift"
        if not summary["lift_success"]:
            summary["exact_blocker_if_failed"] = "Controlled known-target grasp executed but did not lift the tool enough while associated with the gripper."
        return_code = 0 if summary["lift_success"] else 1
    except Exception as exc:
        summary["exact_blocker_if_failed"] = str(exc)
        return_code = 1
    finally:
        save_json_and_text(
            EVIDENCE_DIR / "stage_c_grasp_summary.json",
            EVIDENCE_DIR / "stage_c_grasp_summary.txt",
            "Stage C Grasp Summary",
            summary,
        )
        record_final_summary(
            {
                "rgbd_usable": True,
                "observation_motion_stable": bool(summary.get("observation_joint_reached"))
                and float(summary.get("observation_pose_error") or 999.0) <= POSE_REACHED_TOL,
                "known_target_grasp_attempted": bool(summary.get("pregrasp") or summary.get("descend") or summary.get("retreat")),
                "known_target_grasp_lift_success": bool(summary.get("lift_success")),
                "detection_triggered_grasp_attempted": False,
                "final_result": summary["final_result"],
                "exact_blocker_if_failed": summary["exact_blocker_if_failed"],
            }
        )
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
