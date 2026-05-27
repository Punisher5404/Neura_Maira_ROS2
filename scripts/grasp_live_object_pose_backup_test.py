#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import subprocess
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
from trajectory_msgs.msg import JointTrajectoryPoint

from path_planning_core import (
    ARM_JOINTS,
    OPEN_VALUE,
    TABLE_TOP_Z,
    TOPDOWN_Z_AXIS,
    ArmKinematics,
    ObjectTargetRequest,
    classify_pose_solution,
    generate_object_motion_targets,
    json_dump,
    pose_summary,
    pose_target_to_dict,
)


OUTPUT_DIR = Path("/home/zaryab_khan/maira_ws/generated/path_backup_test")
GENERATED_URDF = Path("/home/zaryab_khan/maira_ws/generated/maira_rg6_reference_project.path_backup_test.urdf")
GRIPPER_TOPIC = "/rg6_reference_controller/commands"
POSE_TOPIC = "/world/empty/pose/info"
TARGET_TOOL = "screwdriver_grasp"
CLOSE_VALUE = 1.30
MOVE_SETTLE_SEC = 1.2
DESCEND_SETTLE_SEC = 1.8
GRIPPER_SETTLE_SEC = 1.5
JOINT_REACHED_TOL = 0.05
POSE_REACHED_TOL = 0.04
SUCCESS_Z_DELTA = 0.04
GRIPPER_ASSOCIATION_DIST = 0.12
OBJECT_LONG_AXIS_LOCAL = np.array([0.0, 1.0, 0.0], dtype=float)
ATTEMPTS = [
    {
        "name": "attempt_01_nominal",
        "request": {
            "approach_height": 0.10,
            "grasp_height": 0.005,
            "retreat_height": 0.16,
            "min_table_clearance": 0.02,
        },
        "xy_offset": [0.0, 0.0, 0.0],
        "close_value": CLOSE_VALUE,
    },
    {
        "name": "attempt_02_lower_descend",
        "request": {
            "approach_height": 0.10,
            "grasp_height": -0.005,
            "retreat_height": 0.18,
            "min_table_clearance": 0.015,
        },
        "xy_offset": [0.0, 0.0, 0.0],
        "close_value": 1.35,
    },
]


def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _extract_float(line: str) -> float:
    return float(line.split(":", 1)[1].strip())


def capture_world_poses(topic: str = POSE_TOPIC, timeout_sec: float = 6.0) -> dict[str, dict[str, list[float] | float]]:
    cmd = [
        "bash",
        "-lc",
        f"timeout {timeout_sec:.0f} gz topic -e -n 1 -t {topic}",
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    poses: dict[str, dict[str, list[float] | float]] = {}
    lines = result.stdout.splitlines()
    current_name: Optional[str] = None
    current_position: dict[str, float] = {}
    current_orientation: dict[str, float] = {}
    section: Optional[str] = None
    for line in lines:
        stripped = line.strip()
        if stripped == "pose {":
            current_name = None
            current_position = {}
            current_orientation = {}
            section = None
            continue
        if stripped.startswith('name: "'):
            current_name = stripped.split('"')[1]
            continue
        if stripped == "position {":
            section = "position"
            continue
        if stripped == "orientation {":
            section = "orientation"
            continue
        if stripped == "}":
            if current_name and len(current_position) == 3 and len(current_orientation) == 4:
                poses[current_name] = {
                    "position": [current_position["x"], current_position["y"], current_position["z"]],
                    "orientation_xyzw": [
                        current_orientation["x"],
                        current_orientation["y"],
                        current_orientation["z"],
                        current_orientation["w"],
                    ],
                }
            section = None
            continue
        if section == "position" and stripped.startswith(("x:", "y:", "z:")):
            current_position[stripped[0]] = _extract_float(stripped)
            continue
        if section == "orientation" and stripped.startswith(("x:", "y:", "z:", "w:")):
            current_orientation[stripped[0]] = _extract_float(stripped)
    return poses


class GraspNode(Node):
    def __init__(self) -> None:
        super().__init__("grasp_live_object_pose_backup_test")
        self.bridge = CvBridge()
        self.latest_images: Dict[str, Image] = {}
        self.latest_joint_state: Optional[JointState] = None
        self.create_subscription(Image, "/overview_camera/image_raw", self._image_cb("overview"), 10)
        self.create_subscription(Image, "/maira7M_camera/image_raw", self._image_cb("maira"), 10)
        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 20)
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

    def current_rg6_joint(self) -> Optional[float]:
        if self.latest_joint_state is None:
            return None
        joint_map = dict(zip(self.latest_joint_state.name, self.latest_joint_state.position))
        return float(joint_map["rg6_joint"]) if "rg6_joint" in joint_map else None

    def publish_gripper(self, value: float, repeats: int = 4) -> None:
        msg = Float64MultiArray(data=[value])
        for _ in range(repeats):
            self.gripper_pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)

    def execute_joint_goal(self, target_joints: np.ndarray, duration_sec: float, timeout_sec: float = 90.0) -> dict:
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

    def wait_until_close(self, target_joints: np.ndarray, timeout_sec: float = 15.0, tolerance: float = JOINT_REACHED_TOL) -> bool:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
            if float(np.max(np.abs(self.current_joint_positions() - target_joints))) <= tolerance:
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


def choose_desired_x_axis(tool_quat: list[float]) -> np.ndarray:
    rotation = quaternion_to_matrix(*tool_quat)
    tool_long_axis = rotation @ OBJECT_LONG_AXIS_LOCAL
    tool_long_axis[2] = 0.0
    if np.linalg.norm(tool_long_axis) < 1e-6:
        tool_long_axis = np.array([1.0, 0.0, 0.0], dtype=float)
    tool_long_axis /= np.linalg.norm(tool_long_axis)
    desired_x_axis = np.cross(tool_long_axis, np.array([0.0, 0.0, -1.0], dtype=float))
    if np.linalg.norm(desired_x_axis) < 1e-6:
        desired_x_axis = np.array([1.0, 0.0, 0.0], dtype=float)
    desired_x_axis /= np.linalg.norm(desired_x_axis)
    if desired_x_axis[0] < 0.0:
        desired_x_axis *= -1.0
    return desired_x_axis


def yaw_deg_from_x_axis(x_axis: np.ndarray) -> float:
    return math.degrees(math.atan2(float(x_axis[1]), float(x_axis[0])))


def sample_tool_pose(tool_name: str, samples: int = 2, delay_sec: float = 0.3) -> dict:
    poses = []
    for _ in range(samples):
        world = capture_world_poses()
        if tool_name not in world:
            raise RuntimeError(f"Live Gazebo pose stream did not contain entity '{tool_name}'.")
        poses.append(world[tool_name])
        time.sleep(delay_sec)
    return poses[-1]


def classify_grasp_stage(solution: dict, target_position: np.ndarray, *, allow_near_table: bool) -> tuple[bool, list[str]]:
    ok, reasons = classify_pose_solution(solution, target_position)
    if allow_near_table:
        reasons = [reason for reason in reasons if reason != "target_z_too_close_to_table"]
        ok = len(reasons) == 0
    return ok, reasons


def pose_error_for_target(current_transform: np.ndarray, target_position: np.ndarray) -> float:
    return float(np.linalg.norm(current_transform[:3, 3] - target_position))


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not GENERATED_URDF.exists():
        raise FileNotFoundError(f"Missing generated URDF: {GENERATED_URDF}")

    initial_world = capture_world_poses()
    available_entities = sorted(name for name in initial_world if name in {"screwdriver_grasp", "spanner", "saw", "hammer"})
    if TARGET_TOOL not in initial_world:
        raise RuntimeError(f"Chosen target '{TARGET_TOOL}' is not present in the live Gazebo pose stream. Available: {available_entities}")

    kinematics = ArmKinematics(GENERATED_URDF)
    rclpy.init()
    node = GraspNode()
    summary: dict[str, object] = {
        "planner": "custom_urdf_fk_ik_topdown_waypoint_grasp_attempt",
        "world_branch": "path_backup_test",
        "canonical_camera_xacro": "/home/zaryab_khan/maira_ws/src/maira7m_custom/urdf/maira7m_rg6_reference.camera_backup_test.urdf.xacro",
        "pose_source": {"type": "gazebo_transport_topic", "topic": POSE_TOPIC},
        "available_entities": available_entities,
        "chosen_tool": TARGET_TOOL,
        "gripper_open_value": OPEN_VALUE,
        "attempts": [],
    }

    try:
        node.wait_for_data()
        initial_joints = node.current_joint_positions()
        staging_target = np.array([0.46, 0.0, 0.98], dtype=float)
        staging_x = np.array([1.0, 0.0, 0.0], dtype=float)
        staging_solution = kinematics.solve_pose(staging_target, staging_x, TOPDOWN_Z_AXIS, initial_joints)
        stage_ok, stage_reasons = classify_pose_solution(staging_solution, staging_target)
        if not stage_ok:
            raise RuntimeError(f"Failed to find staging pose: {stage_reasons}")

        node.publish_gripper(OPEN_VALUE)
        summary["scene_before_images"] = node.save_images("grasp_scene_initial")
        stage_action = node.execute_joint_goal(staging_solution["joints"], duration_sec=6.0)
        stage_reached = bool(stage_action.get("succeeded")) and node.wait_until_close(staging_solution["joints"])
        node.spin_for(MOVE_SETTLE_SEC)
        summary["staging"] = {
            "target": staging_target.tolist(),
            "action": stage_action,
            "joint_reached": stage_reached,
            "achieved_pose": pose_summary(kinematics.fk(node.current_joint_positions())),
        }

        successful_attempt: Optional[dict] = None
        for attempt_cfg in ATTEMPTS:
            attempt_name = str(attempt_cfg["name"])
            live_pose_before = sample_tool_pose(TARGET_TOOL)
            object_center = np.array(live_pose_before["position"], dtype=float) + np.array(attempt_cfg["xy_offset"], dtype=float)
            desired_x_axis = choose_desired_x_axis(live_pose_before["orientation_xyzw"])
            yaw_deg = yaw_deg_from_x_axis(desired_x_axis)
            request = ObjectTargetRequest(
                object_name=TARGET_TOOL,
                object_center=tuple(float(v) for v in object_center),
                yaw_deg=yaw_deg,
                approach_height=float(attempt_cfg["request"]["approach_height"]),
                grasp_height=float(attempt_cfg["request"]["grasp_height"]),
                retreat_height=float(attempt_cfg["request"]["retreat_height"]),
                table_top_z=TABLE_TOP_Z,
                min_table_clearance=float(attempt_cfg["request"]["min_table_clearance"]),
            )
            generated = generate_object_motion_targets(request)
            before_images = node.save_images(f"{attempt_name}_before")

            attempt_record: dict[str, object] = {
                "name": attempt_name,
                "tool_pose_before": live_pose_before,
                "object_center_used": object_center.tolist(),
                "desired_gripper_x_axis": desired_x_axis.tolist(),
                "yaw_deg": yaw_deg,
                "target_request": {
                    "object_name": request.object_name,
                    "object_center": list(request.object_center),
                    "yaw_deg": request.yaw_deg,
                    "approach_height": request.approach_height,
                    "grasp_height": request.grasp_height,
                    "retreat_height": request.retreat_height,
                    "table_top_z": request.table_top_z,
                    "min_table_clearance": request.min_table_clearance,
                },
                "generated_targets": {name: pose_target_to_dict(target) for name, target in generated.items()},
                "gripper_close_value": float(attempt_cfg["close_value"]),
                "images_before": before_images,
            }

            seed = node.current_joint_positions()
            solved = {}
            all_reachable = True
            for name in ("pregrasp", "descend", "retreat"):
                target = generated[name]
                target_position = np.array(target.position, dtype=float)
                solution = kinematics.solve_pose(target_position, np.array(target.desired_x_axis), np.array(target.desired_z_axis), seed)
                ok, reasons = classify_grasp_stage(solution, target_position, allow_near_table=(name == "descend"))
                solved[name] = {
                    "solution": solution,
                    "reachable": ok,
                    "reasons": reasons,
                    "target_position": list(target.position),
                    "fk": pose_summary(solution["transform"]),
                    "joints": [round(float(v), 6) for v in solution["joints"]],
                    "pos_error": round(float(solution["pos_error"]), 6),
                    "x_align": round(float(solution["x_align"]), 6),
                    "z_align": round(float(solution["z_align"]), 6),
                    "limit_margin": round(float(solution["limit_margin"]), 6),
                }
                if not ok:
                    all_reachable = False
                seed = solution["joints"].copy()
            attempt_record["planned_solutions"] = {
                name: {k: v for k, v in data.items() if k != "solution"} for name, data in solved.items()
            }
            if not all_reachable:
                attempt_record["executed"] = False
                attempt_record["failure_reason"] = "one_or_more_generated_targets_failed_reachability_checks"
                summary["attempts"].append(attempt_record)
                json_dump(OUTPUT_DIR / f"{attempt_name}.json", attempt_record)
                continue

            sequence = [
                ("pregrasp", solved["pregrasp"]["solution"], np.array(generated["pregrasp"].position, dtype=float), OPEN_VALUE, 5.0, MOVE_SETTLE_SEC),
                ("descend", solved["descend"]["solution"], np.array(generated["descend"].position, dtype=float), OPEN_VALUE, 3.5, DESCEND_SETTLE_SEC),
                ("close", None, None, float(attempt_cfg["close_value"]), 0.0, GRIPPER_SETTLE_SEC),
                ("retreat", solved["retreat"]["solution"], np.array(generated["retreat"].position, dtype=float), float(attempt_cfg["close_value"]), 4.5, MOVE_SETTLE_SEC),
            ]

            execution: dict[str, object] = {}
            node.publish_gripper(OPEN_VALUE)
            node.spin_for(0.8)
            stage_failure: Optional[str] = None
            for stage_name, solution, target_position, gripper_value, move_sec, settle_sec in sequence:
                node.publish_gripper(gripper_value)
                if solution is None:
                    node.spin_for(settle_sec)
                    reached = True
                    action = {"accepted": True, "status": None, "error_string": "gripper_command_only", "succeeded": True}
                    target_joints = None
                    current_transform = kinematics.fk(node.current_joint_positions())
                    achieved_pose_error = None
                else:
                    action = node.execute_joint_goal(solution["joints"], duration_sec=move_sec)
                    reached = bool(action.get("succeeded")) and node.wait_until_close(solution["joints"])
                    target_joints = solution["joints"]
                    node.spin_for(settle_sec)
                    current_transform = kinematics.fk(node.current_joint_positions())
                    achieved_pose_error = pose_error_for_target(current_transform, target_position)
                stage_images = node.save_images(f"{attempt_name}_{stage_name}")
                stage_tool_pose = sample_tool_pose(TARGET_TOOL, samples=1, delay_sec=0.0)
                stage_grasp_pose = pose_summary(current_transform)
                execution[stage_name] = {
                    "action": action,
                    "joint_reached": reached,
                    "target_joints": None if target_joints is None else [round(float(v), 6) for v in target_joints],
                    "target_position": None if target_position is None else [round(float(v), 6) for v in target_position],
                    "achieved_pose_error": achieved_pose_error,
                    "images": stage_images,
                    "tool_pose": stage_tool_pose,
                    "grasp_pose": stage_grasp_pose,
                    "rg6_joint": node.current_rg6_joint(),
                }
                if solution is not None and (not reached or achieved_pose_error is None or achieved_pose_error > POSE_REACHED_TOL):
                    stage_failure = (
                        f"{stage_name}_did_not_reach_target_state"
                        f"_joint_reached={reached}_achieved_pose_error={achieved_pose_error}"
                    )
                    break

            after_tool_pose = sample_tool_pose(TARGET_TOOL)
            final_grasp_pose = kinematics.fk(node.current_joint_positions())
            tool_z_before = float(live_pose_before["position"][2])
            tool_z_after = float(after_tool_pose["position"][2])
            z_delta = tool_z_after - tool_z_before
            tool_to_gripper_distance = float(
                np.linalg.norm(np.array(after_tool_pose["position"], dtype=float) - final_grasp_pose[:3, 3])
            )
            lifted = tool_z_after > TABLE_TOP_Z + SUCCESS_Z_DELTA
            associated = tool_to_gripper_distance <= GRIPPER_ASSOCIATION_DIST
            grasp_succeeded = bool(lifted and associated)

            attempt_record["executed"] = True
            attempt_record["execution"] = execution
            attempt_record["tool_pose_after"] = after_tool_pose
            attempt_record["tool_z_before"] = tool_z_before
            attempt_record["tool_z_after"] = tool_z_after
            attempt_record["tool_z_delta"] = z_delta
            attempt_record["tool_to_gripper_distance_after_retreat"] = tool_to_gripper_distance
            attempt_record["retreat_grasp_pose"] = pose_summary(final_grasp_pose)
            attempt_record["stage_failure"] = stage_failure
            attempt_record["grasp_succeeded"] = grasp_succeeded
            attempt_record["success_checks"] = {
                "lifted_above_table_threshold": lifted,
                "associated_with_gripper_after_retreat": associated,
                "success_z_delta_threshold": SUCCESS_Z_DELTA,
                "association_distance_threshold": GRIPPER_ASSOCIATION_DIST,
            }
            if not grasp_succeeded:
                if stage_failure is not None:
                    attempt_record["failure_hypothesis"] = "execution_mismatch_between_commanded_and_achieved_arm_state"
                elif abs(z_delta) < 0.01:
                    attempt_record["failure_hypothesis"] = "tool_never_left_table_likely_due_to_gripper_contact_geometry_or_close_force_without_attachment"
                elif not associated:
                    attempt_record["failure_hypothesis"] = "tool_moved_but_did_not_remain_with_gripper_during_retreat"
                else:
                    attempt_record["failure_hypothesis"] = "boundary_motion_or_target_offset_mismatch"

            summary["attempts"].append(attempt_record)
            json_dump(OUTPUT_DIR / f"{attempt_name}.json", attempt_record)
            if grasp_succeeded:
                successful_attempt = attempt_record
                break

        summary["grasp_succeeded"] = successful_attempt is not None
        summary["successful_attempt_name"] = None if successful_attempt is None else successful_attempt["name"]
        json_dump(OUTPUT_DIR / "grasp_attempt_summary.json", summary)

        lines = [
            "Live Object-Pose Grasp Attempt Summary",
            f"chosen_tool={TARGET_TOOL}",
            f"pose_source={POSE_TOPIC}",
            f"grasp_succeeded={summary['grasp_succeeded']}",
        ]
        for attempt in summary["attempts"]:
            lines.append(
                f"{attempt['name']}: executed={attempt.get('executed', False)} success={attempt.get('grasp_succeeded', False)} "
                f"tool_z_before={attempt.get('tool_z_before')} tool_z_after={attempt.get('tool_z_after')} "
                f"tool_to_gripper_distance={attempt.get('tool_to_gripper_distance_after_retreat')}"
            )
        (OUTPUT_DIR / "grasp_attempt_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 0 if summary["grasp_succeeded"] else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
