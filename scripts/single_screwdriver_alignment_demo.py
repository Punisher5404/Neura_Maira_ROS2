#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, Quaternion
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray, String
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint
from vision_msgs.msg import Detection2D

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
)


OUTPUT_DIR = Path("/home/zaryab_khan/maira_ws/generated/single_screwdriver_alignment_demo")
GENERATED_URDF = Path("/home/zaryab_khan/maira_ws/generated/maira_rg6_reference_project.single_screwdriver_alignment_test.urdf")
POSE_TOPIC = "/world/empty/pose/info"
GRIPPER_TOPIC = "/rg6_reference_controller/commands"
TARGET_LABEL = "screwdriver"
TARGET_MODEL = "screwdriver_grasp"
TOOL_CENTER_Z = 0.765
OBSERVATION_TARGET = np.array([0.46, 0.0, 0.98], dtype=float)
OBSERVATION_X_AXIS = np.array([1.0, 0.0, 0.0], dtype=float)
PREGRASP_HEIGHT = 0.11
NEAR_DESCEND_HEIGHT = 0.045
RETREAT_HEIGHT = 0.17
MOVE_SETTLE_SEC = 1.2
NEAR_DESCEND_SETTLE_SEC = 1.5
JOINT_REACHED_TOL = 0.05
POSE_REACHED_TOL = 0.04
DETECTION_SCORE_MIN = 0.35
DETECTION_WINDOW_SEC = 2.0
DETECTION_MIN_SAMPLES = 5
POINT_STD_MAX = 0.02
POINT_SPAN_MAX = 0.05
WORLD_FRAMES = {"world", "maira7M_root_link"}


def str_to_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rotate_vector(quaternion: Quaternion, vector: np.ndarray) -> np.ndarray:
    qx = quaternion.x
    qy = quaternion.y
    qz = quaternion.z
    qw = quaternion.w
    x, y, z = vector.tolist()
    uvx = (qy * z) - (qz * y)
    uvy = (qz * x) - (qx * z)
    uvz = (qx * y) - (qy * x)
    uuvx = (qy * uvz) - (qz * uvy)
    uuvy = (qz * uvx) - (qx * uvz)
    uuvz = (qx * uvy) - (qy * uvx)
    return np.array(
        [
            x + (2.0 * ((qw * uvx) + uuvx)),
            y + (2.0 * ((qw * uvy) + uuvy)),
            z + (2.0 * ((qw * uvz) + uuvz)),
        ],
        dtype=float,
    )


def _extract_float(line: str) -> float:
    return float(line.split(":", 1)[1].strip())


def capture_world_poses(topic: str = POSE_TOPIC, timeout_sec: float = 6.0) -> dict[str, dict[str, list[float] | float]]:
    cmd = ["bash", "-lc", f"timeout {timeout_sec:.0f} gz topic -e -n 1 -t {topic}"]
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


def sample_tool_pose(tool_name: str, samples: int = 2, delay_sec: float = 0.25) -> dict[str, Any]:
    poses = []
    for _ in range(samples):
        world = capture_world_poses()
        if tool_name not in world:
            raise RuntimeError(f"Live Gazebo pose stream did not contain entity '{tool_name}'.")
        poses.append(world[tool_name])
        time.sleep(delay_sec)
    return poses[-1]


def choose_pick_yaw_deg(tool_quat: list[float]) -> float:
    rotation = quaternion_to_matrix(*tool_quat)
    tool_long_axis = rotation @ np.array([0.0, 1.0, 0.0], dtype=float)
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
    return float(math.degrees(math.atan2(float(desired_x_axis[1]), float(desired_x_axis[0]))))


def classify_stage(solution: dict[str, Any], target_position: np.ndarray, *, allow_near_table: bool) -> tuple[bool, list[str]]:
    ok, reasons = classify_pose_solution(solution, target_position)
    if allow_near_table:
        reasons = [reason for reason in reasons if reason != "target_z_too_close_to_table"]
        ok = len(reasons) == 0
    return ok, reasons


def build_request(center: np.ndarray, yaw_deg: float, approach_height: float, grasp_height: float, retreat_height: float) -> ObjectTargetRequest:
    return ObjectTargetRequest(
        object_name=TARGET_MODEL,
        object_center=(float(center[0]), float(center[1]), float(center[2])),
        yaw_deg=yaw_deg,
        approach_height=approach_height,
        grasp_height=grasp_height,
        retreat_height=retreat_height,
        table_top_z=TABLE_TOP_Z,
        min_table_clearance=0.015,
    )


def pose_error_for_target(current_transform: np.ndarray, target_position: np.ndarray) -> float:
    return float(np.linalg.norm(current_transform[:3, 3] - target_position))


@dataclass
class StableObservation:
    frame_id: str
    score_mean: float
    score_min: float
    raw_points: list[list[float]]
    xy_mean: list[float]
    xy_std: list[float]
    span_xy: list[float]
    raw_world_point: list[float]
    motion_point: list[float]


class AlignmentDemoNode(Node):
    def __init__(self) -> None:
        super().__init__("single_screwdriver_alignment_demo")
        self.bridge = CvBridge()
        self.latest_joint_state: Optional[JointState] = None
        self.latest_images: dict[str, Image] = {}
        self.latest_target_point: Optional[PoseStamped] = None
        self.detection_window: deque[dict[str, Any]] = deque()
        self.point_window: deque[dict[str, Any]] = deque()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 20)
        self.create_subscription(Image, "/maira7M_camera/image_raw", self._image_cb("maira"), 10)
        self.create_subscription(Image, "/overview_camera/image_raw", self._image_cb("overview"), 10)
        self.create_subscription(Image, "/tool_debug_image", self._image_cb("tool_debug"), 10)
        self.create_subscription(Detection2D, "/target_tool_detection", self._target_detection_cb, 20)
        self.create_subscription(PoseStamped, "/target_tool_point", self._target_point_cb, 20)

        self.tool_request_pub = self.create_publisher(String, "/tool_request", 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray, GRIPPER_TOPIC, 10)
        self.arm_action = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
        self.step_log: list[dict[str, Any]] = []

    def _joint_state_cb(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def _image_cb(self, key: str):
        def callback(msg: Image) -> None:
            self.latest_images[key] = msg

        return callback

    def _target_detection_cb(self, msg: Detection2D) -> None:
        score = max((float(result.hypothesis.score) for result in msg.results), default=0.0)
        self.detection_window.append(
            {
                "stamp": time.time(),
                "score": score,
                "bbox_center": [float(msg.bbox.center.position.x), float(msg.bbox.center.position.y)],
                "bbox_size": [float(msg.bbox.size_x), float(msg.bbox.size_y)],
            }
        )
        self._trim_window(self.detection_window)

    def _target_point_cb(self, msg: PoseStamped) -> None:
        self.latest_target_point = msg
        self.point_window.append(
            {
                "stamp": time.time(),
                "frame_id": msg.header.frame_id,
                "point": [float(msg.pose.position.x), float(msg.pose.position.y), float(msg.pose.position.z)],
            }
        )
        self._trim_window(self.point_window)

    @staticmethod
    def _trim_window(window: deque[dict[str, Any]]) -> None:
        cutoff = time.time() - DETECTION_WINDOW_SEC
        while window and window[0]["stamp"] < cutoff:
            window.popleft()

    def wait_for_streams(self, timeout_sec: float = 25.0) -> None:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
            if (
                self.latest_joint_state is not None
                and "maira" in self.latest_images
                and "overview" in self.latest_images
                and "tool_debug" in self.latest_images
            ):
                if self.arm_action.wait_for_server(timeout_sec=0.2):
                    return
        raise RuntimeError("Timed out waiting for joint states, camera images, debug image, or arm action server.")

    def current_joint_positions(self) -> np.ndarray:
        if self.latest_joint_state is None:
            raise RuntimeError("No joint state available.")
        joint_map = dict(zip(self.latest_joint_state.name, self.latest_joint_state.position))
        return np.array([joint_map.get(joint, 0.0) for joint in ARM_JOINTS], dtype=float)

    def current_rg6_joint(self) -> Optional[float]:
        if self.latest_joint_state is None:
            return None
        joint_map = dict(zip(self.latest_joint_state.name, self.latest_joint_state.position))
        if "rg6_joint" not in joint_map:
            return None
        return float(joint_map["rg6_joint"])

    def spin_for(self, duration_sec: float) -> None:
        deadline = time.time() + duration_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)

    def publish_tool_request(self, label: str, repeats: int = 4) -> None:
        msg = String(data=label)
        for _ in range(repeats):
            self.tool_request_pub.publish(msg)
            self.spin_for(0.15)

    def publish_gripper(self, value: float, repeats: int = 4) -> None:
        msg = Float64MultiArray(data=[value])
        for _ in range(repeats):
            self.gripper_pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)

    def execute_joint_goal(self, target_joints: np.ndarray, duration_sec: float, timeout_sec: float = 90.0) -> dict[str, Any]:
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
            if not cv2.imwrite(str(path), image):
                raise RuntimeError(f"Failed to save image to {path}")
            saved[key] = str(path)
        return saved

    def transform_pose_to_world(self, pose_msg: PoseStamped) -> PoseStamped:
        if pose_msg.header.frame_id in WORLD_FRAMES:
            transformed = PoseStamped()
            transformed.header = pose_msg.header
            transformed.header.frame_id = "world"
            transformed.pose = pose_msg.pose
            return transformed

        try:
            transform = self.tf_buffer.lookup_transform(
                "world",
                pose_msg.header.frame_id,
                rclpy.time.Time.from_msg(pose_msg.header.stamp),
            )
        except TransformException:
            transform = self.tf_buffer.lookup_transform("world", pose_msg.header.frame_id, rclpy.time.Time())

        translation = transform.transform.translation
        rotation = transform.transform.rotation
        point = np.array([pose_msg.pose.position.x, pose_msg.pose.position.y, pose_msg.pose.position.z], dtype=float)
        rotated = rotate_vector(rotation, point)
        transformed = PoseStamped()
        transformed.header.stamp = pose_msg.header.stamp
        transformed.header.frame_id = "world"
        transformed.pose.position.x = float(translation.x + rotated[0])
        transformed.pose.position.y = float(translation.y + rotated[1])
        transformed.pose.position.z = float(translation.z + rotated[2])
        transformed.pose.orientation.w = 1.0
        return transformed

    def wait_for_stable_target(self, timeout_sec: float = 12.0) -> StableObservation:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
            if len(self.detection_window) < DETECTION_MIN_SAMPLES or len(self.point_window) < DETECTION_MIN_SAMPLES:
                continue
            scores = [entry["score"] for entry in self.detection_window]
            if min(scores) < DETECTION_SCORE_MIN:
                continue
            frames = {entry["frame_id"] for entry in self.point_window}
            if len(frames) != 1:
                continue

            points = np.array([entry["point"] for entry in self.point_window], dtype=float)
            xy = points[:, :2]
            xy_std = np.std(xy, axis=0)
            xy_span = np.max(xy, axis=0) - np.min(xy, axis=0)
            if float(np.max(xy_std)) > POINT_STD_MAX or float(np.max(xy_span)) > POINT_SPAN_MAX:
                continue

            raw_world_pose = PoseStamped()
            raw_world_pose.header.frame_id = self.point_window[-1]["frame_id"]
            raw_world_pose.pose.position.x = float(np.mean(points[:, 0]))
            raw_world_pose.pose.position.y = float(np.mean(points[:, 1]))
            raw_world_pose.pose.position.z = float(np.mean(points[:, 2]))
            raw_world_pose.pose.orientation.w = 1.0
            world_pose = self.transform_pose_to_world(raw_world_pose)

            raw_world_point = [
                float(world_pose.pose.position.x),
                float(world_pose.pose.position.y),
                float(world_pose.pose.position.z),
            ]
            motion_point = [raw_world_point[0], raw_world_point[1], TOOL_CENTER_Z]
            return StableObservation(
                frame_id=raw_world_pose.header.frame_id,
                score_mean=float(np.mean(scores)),
                score_min=float(min(scores)),
                raw_points=points.tolist(),
                xy_mean=[float(np.mean(xy[:, 0])), float(np.mean(xy[:, 1]))],
                xy_std=[float(xy_std[0]), float(xy_std[1])],
                span_xy=[float(xy_span[0]), float(xy_span[1])],
                raw_world_point=raw_world_point,
                motion_point=motion_point,
            )
        raise RuntimeError("Timed out waiting for stable screwdriver detection and localized point.")

    def record_step(self, name: str, **payload: Any) -> None:
        event = {"step": name, "time_wall": time.time(), **payload}
        self.step_log.append(event)
        json_dump(OUTPUT_DIR / "step_log.json", self.step_log)


def solve_targets(kinematics: ArmKinematics, seed: np.ndarray, request: ObjectTargetRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    generated = generate_object_motion_targets(request)
    solved: dict[str, Any] = {}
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
        ok, reasons = classify_stage(solution, target_position, allow_near_table=(name == "descend"))
        solved[name] = {
            "target_position": target_position,
            "solution": solution,
            "reachable": ok,
            "reasons": reasons,
            "fk": pose_summary(solution["transform"]),
            "joints": [round(float(v), 6) for v in solution["joints"]],
            "pos_error": round(float(solution["pos_error"]), 6),
            "x_align": round(float(solution["x_align"]), 6),
            "z_align": round(float(solution["z_align"]), 6),
            "limit_margin": round(float(solution["limit_margin"]), 6),
        }
        solve_seed = solution["joints"].copy()
    return generated, solved


def capture_checkpoint(
    node: AlignmentDemoNode,
    kinematics: ArmKinematics,
    checkpoint_name: str,
    target_pose: Optional[list[float]],
    localized_point: Optional[list[float]],
) -> dict[str, Any]:
    current_transform = kinematics.fk(node.current_joint_positions())
    payload = {
        "checkpoint": checkpoint_name,
        "images": node.save_images(checkpoint_name),
        "achieved_pose": pose_summary(current_transform),
        "rg6_joint": node.current_rg6_joint(),
        "localized_point_world": localized_point,
        "target_pose_world": target_pose,
        "live_tool_pose": sample_tool_pose(TARGET_MODEL),
    }
    json_dump(OUTPUT_DIR / f"{checkpoint_name}.json", payload)
    node.record_step(checkpoint_name, **payload)
    return payload


def run_motion_stage(
    node: AlignmentDemoNode,
    kinematics: ArmKinematics,
    step_name: str,
    solution: dict[str, Any],
    target_position: np.ndarray,
    duration_sec: float,
    settle_sec: float,
    localized_point: list[float],
) -> dict[str, Any]:
    action = node.execute_joint_goal(solution["joints"], duration_sec=duration_sec)
    joint_reached = bool(action.get("succeeded")) and node.wait_until_close(solution["joints"])
    node.spin_for(settle_sec)
    current_transform = kinematics.fk(node.current_joint_positions())
    pose_error = pose_error_for_target(current_transform, target_position)
    result = {
        "action": action,
        "joint_reached": joint_reached,
        "target_pose_world": [float(v) for v in target_position],
        "target_joints": [round(float(v), 6) for v in solution["joints"]],
        "achieved_pose": pose_summary(current_transform),
        "achieved_pose_error": pose_error,
        "rg6_joint": node.current_rg6_joint(),
        "images": node.save_images(step_name),
        "live_tool_pose": sample_tool_pose(TARGET_MODEL),
        "localized_point_world": localized_point,
    }
    json_dump(OUTPUT_DIR / f"{step_name}.json", result)
    node.record_step(step_name, **result)
    return result


def write_summary_text(summary: dict[str, Any]) -> None:
    lines = [
        "Single Screwdriver Alignment Demo Summary",
        f"result={summary['result']}",
        f"target_label={summary['target_label']}",
        f"target_model={summary['target_model']}",
    ]
    stable = summary.get("stable_detection")
    if stable:
        lines.append(
            "stable_detection="
            f"frame={stable['frame_id']} score_min={stable['score_min']:.3f} "
            f"raw_world_point={stable['raw_world_point']} motion_point={stable['motion_point']}"
        )
    if "localized_point_xy_error_vs_live_model" in summary:
        lines.append(f"localized_point_xy_error_vs_live_model={summary['localized_point_xy_error_vs_live_model']}")
    for step_name, step in summary.get("steps", {}).items():
        lines.append(
            f"{step_name}: joint_reached={step.get('joint_reached')} "
            f"pose_error={step.get('achieved_pose_error')} target_pose_world={step.get('target_pose_world')}"
        )
    lines.append("question=Is the screwdriver inside the gripper capture range?")
    (OUTPUT_DIR / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single screwdriver alignment validation demo.")
    parser.add_argument("--execute-grasp", type=str_to_bool, default=False, help="Reserved for later; default false.")
    parser.add_argument("--near-descend", type=str_to_bool, default=True, help="Move to a near-descend checkpoint.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not GENERATED_URDF.exists():
        raise FileNotFoundError(f"Missing generated URDF: {GENERATED_URDF}")

    if args.execute_grasp:
        raise RuntimeError("execute-grasp=true is not enabled in this debug demo; the flow stops before grasp/contact.")

    kinematics = ArmKinematics(GENERATED_URDF)
    rclpy.init()
    node = AlignmentDemoNode()
    summary: dict[str, Any] = {
        "result": "failure",
        "target_label": TARGET_LABEL,
        "target_model": TARGET_MODEL,
        "generated_urdf": str(GENERATED_URDF),
        "output_dir": str(OUTPUT_DIR),
        "camera_mount": "canonical fixed wrist camera on maira7M_link7 via maira7m_rg6_reference.camera_backup_test.urdf.xacro",
        "execute_grasp": bool(args.execute_grasp),
        "near_descend_enabled": bool(args.near_descend),
        "steps": {},
        "question": "Is the screwdriver inside the gripper capture range?",
    }

    try:
        node.wait_for_streams()
        node.publish_gripper(OPEN_VALUE)
        node.spin_for(0.8)

        summary["steps"]["initial"] = capture_checkpoint(node, kinematics, "initial", None, None)

        observation_solution = kinematics.solve_pose(
            OBSERVATION_TARGET,
            OBSERVATION_X_AXIS,
            TOPDOWN_Z_AXIS,
            node.current_joint_positions(),
        )
        observation_ok, observation_reasons = classify_pose_solution(observation_solution, OBSERVATION_TARGET)
        summary["observation_plan"] = {
            "reachable": observation_ok,
            "reasons": observation_reasons,
            "target_position": [float(v) for v in OBSERVATION_TARGET],
            "fk": pose_summary(observation_solution["transform"]),
        }
        if not observation_ok:
            raise RuntimeError(f"Failed to solve observation pose: {observation_reasons}")

        observation_move = run_motion_stage(
            node,
            kinematics,
            "observation_move",
            observation_solution,
            OBSERVATION_TARGET,
            6.0,
            MOVE_SETTLE_SEC,
            [],
        )
        summary["steps"]["observation_move"] = observation_move
        if observation_move["achieved_pose_error"] > POSE_REACHED_TOL:
            raise RuntimeError("Observation pose did not converge closely enough.")

        node.publish_tool_request(TARGET_LABEL)
        stable = node.wait_for_stable_target()
        summary["stable_detection"] = asdict(stable)
        node.record_step("stable_detection", **summary["stable_detection"])

        live_tool_pose = sample_tool_pose(TARGET_MODEL)
        summary["live_tool_pose_after_detection"] = live_tool_pose
        summary["localized_point_xy_error_vs_live_model"] = [
            float(stable.motion_point[0] - float(live_tool_pose["position"][0])),
            float(stable.motion_point[1] - float(live_tool_pose["position"][1])),
        ]
        summary["steps"]["observation_checkpoint"] = capture_checkpoint(
            node,
            kinematics,
            "observation_checkpoint",
            OBSERVATION_TARGET.tolist(),
            stable.motion_point,
        )

        pick_yaw_deg = choose_pick_yaw_deg(live_tool_pose["orientation_xyzw"])
        request = build_request(
            np.array(stable.motion_point, dtype=float),
            pick_yaw_deg,
            PREGRASP_HEIGHT,
            NEAR_DESCEND_HEIGHT,
            RETREAT_HEIGHT,
        )
        targets, solved = solve_targets(kinematics, node.current_joint_positions(), request)
        summary["alignment_request"] = asdict(request)
        summary["alignment_targets"] = {name: asdict(target) for name, target in targets.items()}
        summary["alignment_solutions"] = {
            name: {k: v for k, v in payload.items() if k not in {"solution", "target_position"}}
            for name, payload in solved.items()
        }
        for name, payload in solved.items():
            if not payload["reachable"]:
                raise RuntimeError(f"{name} target failed reachability checks: {payload['reasons']}")

        pregrasp_result = run_motion_stage(
            node,
            kinematics,
            "pregrasp_checkpoint",
            solved["pregrasp"]["solution"],
            solved["pregrasp"]["target_position"],
            5.0,
            MOVE_SETTLE_SEC,
            stable.motion_point,
        )
        summary["steps"]["pregrasp_checkpoint"] = pregrasp_result
        if pregrasp_result["achieved_pose_error"] > POSE_REACHED_TOL:
            raise RuntimeError("Pregrasp checkpoint did not converge closely enough.")

        if args.near_descend:
            near_descend_result = run_motion_stage(
                node,
                kinematics,
                "near_descend_checkpoint",
                solved["descend"]["solution"],
                solved["descend"]["target_position"],
                3.5,
                NEAR_DESCEND_SETTLE_SEC,
                stable.motion_point,
            )
            summary["steps"]["near_descend_checkpoint"] = near_descend_result
            if near_descend_result["achieved_pose_error"] > POSE_REACHED_TOL:
                raise RuntimeError("Near-descend checkpoint did not converge closely enough.")

        summary["result"] = "checkpoint_pause_ready"
        question_path = OUTPUT_DIR / "user_confirmation_question.txt"
        question_path.write_text("Is the screwdriver inside the gripper capture range?\n", encoding="utf-8")
        summary["question_file"] = str(question_path)
        print("Is the screwdriver inside the gripper capture range?")
        return 0
    except Exception as exc:
        summary["error"] = str(exc)
        if "stable_detection" in summary:
            summary["result"] = "motion_or_alignment_failed"
        else:
            summary["result"] = "startup_or_perception_failed"
        return_code = 1
    finally:
        summary["step_log_path"] = str(OUTPUT_DIR / "step_log.json")
        json_dump(OUTPUT_DIR / "summary.json", summary)
        write_summary_text(summary)
        node.destroy_node()
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except RuntimeError:
                pass
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
