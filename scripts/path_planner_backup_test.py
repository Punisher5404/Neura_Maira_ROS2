#!/usr/bin/env python3
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from cv_bridge import CvBridge
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from path_planning_core import (
    ARM_JOINTS,
    OPEN_VALUE,
    TABLE_TOP_Z,
    TOPDOWN_Z_AXIS,
    ArmKinematics,
    build_default_target_cases,
    classify_pose_solution,
    json_dump,
    pose_summary,
    yaw_to_x_axis,
)


OUTPUT_DIR = Path("/home/zaryab_khan/maira_ws/generated/path_backup_test")
GENERATED_URDF = Path("/home/zaryab_khan/maira_ws/generated/maira_rg6_reference_project.path_backup_test.urdf")
ARM_TOPIC = "/arm_controller/joint_trajectory"
GRIPPER_TOPIC = "/rg6_reference_controller/commands"
APPROACH_OFFSET_Z = 0.12
DESCEND_SETTLE_SEC = 1.8
MOVE_SETTLE_SEC = 1.2
JOINT_REACHED_TOL = 0.05
POSE_REACHED_TOL = 0.04
TEST_TARGETS = build_default_target_cases()
EXECUTED_TARGET_NAMES = {"center_safe", "left_safe", "right_edge", "far_boundary"}


class PathPlannerNode(Node):
    def __init__(self) -> None:
        super().__init__("path_planner_backup_test")
        self.bridge = CvBridge()
        self.latest_images: Dict[str, Image] = {}
        self.latest_joint_state: Optional[JointState] = None
        self.create_subscription(Image, "/overview_camera/image_raw", self._image_cb("overview"), 10)
        self.create_subscription(Image, "/maira7M_camera/image_raw", self._image_cb("maira"), 10)
        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 20)
        self.arm_pub = self.create_publisher(JointTrajectory, ARM_TOPIC, 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray, GRIPPER_TOPIC, 10)
        self.arm_action = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")

    def _image_cb(self, key: str):
        def cb(msg: Image) -> None:
            self.latest_images[key] = msg

        return cb

    def _joint_state_cb(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def wait_for_data(self, timeout_sec: float = 20.0) -> None:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
            if self.latest_joint_state is not None and "overview" in self.latest_images and "maira" in self.latest_images:
                if self.arm_action.wait_for_server(timeout_sec=0.2):
                    return
        raise RuntimeError("Timed out waiting for image, joint state, or trajectory action streams.")

    def current_joint_positions(self) -> np.ndarray:
        if self.latest_joint_state is None:
            raise RuntimeError("No joint state available.")
        joint_map = dict(zip(self.latest_joint_state.name, self.latest_joint_state.position))
        return np.array([joint_map.get(joint, 0.0) for joint in ARM_JOINTS], dtype=float)

    def publish_gripper(self, value: float) -> None:
        self.gripper_pub.publish(Float64MultiArray(data=[value]))

    def execute_joint_goal(self, target_joints: np.ndarray, duration_sec: float, timeout_sec: float) -> dict:
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        point = JointTrajectoryPoint()
        point.positions = target_joints.tolist()
        sec = int(duration_sec)
        nanosec = int(round((duration_sec - sec) * 1_000_000_000))
        point.time_from_start.sec = sec
        point.time_from_start.nanosec = nanosec
        goal.trajectory.points = [point]

        send_future = self.arm_action.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future, timeout_sec=timeout_sec)
        goal_handle = send_future.result()
        if goal_handle is None:
            return {"accepted": False, "status": None, "error_string": "send_goal_timeout"}
        if not goal_handle.accepted:
            return {"accepted": False, "status": None, "error_string": "goal_rejected"}

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=timeout_sec)
        result = result_future.result()
        if result is None:
            return {"accepted": True, "status": None, "error_string": "result_timeout"}
        return {
            "accepted": True,
            "status": int(result.status),
            "error_code": int(result.result.error_code),
            "error_string": result.result.error_string,
            "succeeded": result.status == GoalStatus.STATUS_SUCCEEDED and int(result.result.error_code) == 0,
        }

    def spin_for(self, duration_sec: float) -> None:
        deadline = time.time() + duration_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)

    def wait_until_close(self, target_joints: np.ndarray, timeout_sec: float = 12.0, tolerance: float = JOINT_REACHED_TOL) -> bool:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
            current = self.current_joint_positions()
            if float(np.max(np.abs(current - target_joints))) <= tolerance:
                return True
        return False

    def save_images(self, stem: str) -> dict[str, str]:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        saved: dict[str, str] = {}
        for key, msg in self.latest_images.items():
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            path = OUTPUT_DIR / f"{stem}_{key}.png"
            cv2.imwrite(str(path), image)
            saved[key] = str(path)
        return saved

def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not GENERATED_URDF.exists():
        raise FileNotFoundError(f"Missing generated URDF: {GENERATED_URDF}")

    kinematics = ArmKinematics(GENERATED_URDF)
    rclpy.init()
    node = PathPlannerNode()

    try:
        node.wait_for_data()
        node.publish_gripper(OPEN_VALUE)
        node.spin_for(1.0)

        initial_joints = node.current_joint_positions()
        home_target = np.array([0.46, 0.0, 0.98], dtype=float)
        home_axis = yaw_to_x_axis(0.0)
        home_solution = kinematics.solve_pose(home_target, home_axis, TOPDOWN_Z_AXIS, initial_joints)
        home_ok, home_reasons = classify_pose_solution(home_solution, home_target)
        if not home_ok:
            raise RuntimeError(f"Failed to find staging pose: {home_reasons}")

        summary = {
            "planner": "custom_urdf_fk_ik_topdown_waypoint_planner",
            "generated_urdf": str(GENERATED_URDF),
            "world_branch": "path_backup_test",
            "table_top_z": TABLE_TOP_Z,
            "targets": [],
            "staging_pose": pose_summary(home_solution["transform"]),
        }

        node.save_images("scene_initial")
        home_action = node.execute_joint_goal(home_solution["joints"], duration_sec=6.0, timeout_sec=90.0)
        home_reached = bool(home_action.get("succeeded")) and node.wait_until_close(home_solution["joints"], timeout_sec=15.0)
        node.spin_for(MOVE_SETTLE_SEC)
        summary["staging_execution"] = {
            "joint_reached": home_reached,
            "action": home_action,
            "achieved_pose": pose_summary(kinematics.fk(node.current_joint_positions())),
        }

        seed = node.current_joint_positions()
        any_executed = False
        for index, case in enumerate(TEST_TARGETS, start=1):
            case_prefix = f"target_{index:02d}_{case.name}"
            desired_x = yaw_to_x_axis(case.yaw_deg)
            target_position = np.array(case.position, dtype=float)
            approach_position = target_position + np.array([0.0, 0.0, APPROACH_OFFSET_Z], dtype=float)

            target_record = {
                "name": case.name,
                "position": list(case.position),
                "yaw_deg": case.yaw_deg,
                "expected_reachable": case.expected_reachable,
                "note": case.note,
                "approach_position": approach_position.tolist(),
            }

            before_images = node.save_images(f"{case_prefix}_before")
            target_record["before_images"] = before_images

            try:
                approach_solution = kinematics.solve_pose(approach_position, desired_x, TOPDOWN_Z_AXIS, seed)
                descend_solution = kinematics.solve_pose(target_position, desired_x, TOPDOWN_Z_AXIS, approach_solution["joints"])
                approach_ok, approach_reasons = classify_pose_solution(approach_solution, approach_position)
                descend_ok, descend_reasons = classify_pose_solution(descend_solution, target_position)
            except Exception as exc:
                target_record["reachable"] = False
                target_record["rejection_reason"] = str(exc)
                target_record["executed"] = False
                summary["targets"].append(target_record)
                json_dump(OUTPUT_DIR / f"{case_prefix}.json", target_record)
                continue

            target_record["approach_solution"] = {
                "joints": [round(float(v), 6) for v in approach_solution["joints"]],
                "pos_error": round(approach_solution["pos_error"], 6),
                "x_align": round(approach_solution["x_align"], 6),
                "z_align": round(approach_solution["z_align"], 6),
                "limit_margin": round(approach_solution["limit_margin"], 6),
                "fk": pose_summary(approach_solution["transform"]),
            }
            target_record["descend_solution"] = {
                "joints": [round(float(v), 6) for v in descend_solution["joints"]],
                "pos_error": round(descend_solution["pos_error"], 6),
                "x_align": round(descend_solution["x_align"], 6),
                "z_align": round(descend_solution["z_align"], 6),
                "limit_margin": round(descend_solution["limit_margin"], 6),
                "fk": pose_summary(descend_solution["transform"]),
            }

            reachable = approach_ok and descend_ok
            reasons = []
            if not approach_ok:
                reasons.extend([f"approach:{reason}" for reason in approach_reasons])
            if not descend_ok:
                reasons.extend([f"descend:{reason}" for reason in descend_reasons])
            target_record["reachable"] = reachable
            target_record["rejection_reasons"] = reasons

            if not reachable:
                target_record["executed"] = False
                summary["targets"].append(target_record)
                json_dump(OUTPUT_DIR / f"{case_prefix}.json", target_record)
                continue

            if case.name not in EXECUTED_TARGET_NAMES:
                target_record["executed"] = False
                target_record["execution_success"] = False
                target_record["execution_skipped"] = "classification_only_to_limit_live_runtime"
                summary["targets"].append(target_record)
                json_dump(OUTPUT_DIR / f"{case_prefix}.json", target_record)
                seed = descend_solution["joints"].copy()
                continue

            current_joints = node.current_joint_positions()
            target_record["planned_waypoints"] = [
                [round(float(v), 6) for v in approach_solution["joints"]],
                [round(float(v), 6) for v in descend_solution["joints"]],
                [round(float(v), 6) for v in approach_solution["joints"]],
            ]
            target_record["joint_start"] = [round(float(v), 6) for v in current_joints]

            approach_action = node.execute_joint_goal(approach_solution["joints"], duration_sec=5.0, timeout_sec=90.0)
            reached_approach = bool(approach_action.get("succeeded")) and node.wait_until_close(
                approach_solution["joints"], timeout_sec=15.0
            )
            node.spin_for(MOVE_SETTLE_SEC)
            target_images_approach = node.save_images(f"{case_prefix}_approach")
            achieved_approach_pose = kinematics.fk(node.current_joint_positions())
            approach_pose_error = float(np.linalg.norm(achieved_approach_pose[:3, 3] - approach_position))

            descend_action = node.execute_joint_goal(descend_solution["joints"], duration_sec=3.5, timeout_sec=90.0)
            reached_descend = bool(descend_action.get("succeeded")) and node.wait_until_close(
                descend_solution["joints"], timeout_sec=15.0
            )
            node.spin_for(DESCEND_SETTLE_SEC)
            target_images_descend = node.save_images(f"{case_prefix}_descend")
            achieved_descend_pose = kinematics.fk(node.current_joint_positions())
            descend_pose_error = float(np.linalg.norm(achieved_descend_pose[:3, 3] - target_position))

            retreat_action = node.execute_joint_goal(approach_solution["joints"], duration_sec=4.5, timeout_sec=90.0)
            reached_retreat = bool(retreat_action.get("succeeded")) and node.wait_until_close(
                approach_solution["joints"], timeout_sec=15.0
            )
            node.spin_for(MOVE_SETTLE_SEC)
            target_images_after = node.save_images(f"{case_prefix}_after")
            achieved_retreat_pose = kinematics.fk(node.current_joint_positions())
            retreat_pose_error = float(np.linalg.norm(achieved_retreat_pose[:3, 3] - approach_position))

            target_record["execution"] = {
                "reached_approach": reached_approach,
                "reached_descend": reached_descend,
                "reached_retreat": reached_retreat,
                "approach_action": approach_action,
                "descend_action": descend_action,
                "retreat_action": retreat_action,
                "achieved_approach_pose": pose_summary(achieved_approach_pose),
                "achieved_approach_pos_error": round(approach_pose_error, 6),
                "achieved_descend_pose": pose_summary(achieved_descend_pose),
                "achieved_descend_pos_error": round(descend_pose_error, 6),
                "achieved_retreat_pose": pose_summary(achieved_retreat_pose),
                "achieved_retreat_pos_error": round(retreat_pose_error, 6),
                "joint_finish": [round(float(v), 6) for v in node.current_joint_positions()],
                "image_sets": {
                    "approach": target_images_approach,
                    "descend": target_images_descend,
                    "after": target_images_after,
                },
            }
            target_record["executed"] = True
            target_record["execution_success"] = bool(
                reached_approach
                and reached_descend
                and reached_retreat
                and approach_pose_error <= POSE_REACHED_TOL
                and descend_pose_error <= POSE_REACHED_TOL
                and retreat_pose_error <= POSE_REACHED_TOL
            )
            any_executed = True
            seed = approach_solution["joints"].copy()
            summary["targets"].append(target_record)
            json_dump(OUTPUT_DIR / f"{case_prefix}.json", target_record)

        summary["reachable_count"] = sum(1 for item in summary["targets"] if item.get("reachable"))
        summary["executed_count"] = sum(1 for item in summary["targets"] if item.get("executed"))
        summary["execution_success_count"] = sum(1 for item in summary["targets"] if item.get("execution_success"))
        summary["unreachable_count"] = sum(1 for item in summary["targets"] if not item.get("reachable"))
        summary["any_executed"] = any_executed
        final_pose = kinematics.fk(node.current_joint_positions())
        summary["final_grasp_pose"] = pose_summary(final_pose)

        json_dump(OUTPUT_DIR / "path_planner_summary.json", summary)

        lines = [
            "Path Planner Backup Test Summary",
            "planner=custom_urdf_fk_ik_topdown_waypoint_planner",
            f"generated_urdf={GENERATED_URDF}",
            f"table_top_z={TABLE_TOP_Z:.3f}",
            f"reachable_count={summary['reachable_count']}",
            f"unreachable_count={summary['unreachable_count']}",
            f"executed_count={summary['executed_count']}",
            f"execution_success_count={summary['execution_success_count']}",
        ]
        for item in summary["targets"]:
            line = (
                f"{item['name']}: reachable={item.get('reachable')} expected={item.get('expected_reachable')} "
                f"executed={item.get('executed', False)} success={item.get('execution_success', False)}"
            )
            if item.get("rejection_reasons"):
                line += f" reasons={','.join(item['rejection_reasons'])}"
            if item.get("rejection_reason"):
                line += f" reasons={item['rejection_reason']}"
            if item.get("execution"):
                line += f" descend_error={item['execution']['achieved_descend_pos_error']:.4f}"
            lines.append(line)
        (OUTPUT_DIR / "path_planner_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(OUTPUT_DIR / "path_planner_summary.txt")
        return 0 if any_executed else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
