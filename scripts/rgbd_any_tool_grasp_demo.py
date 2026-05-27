#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import subprocess
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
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


OUTPUT_DIR = Path("/home/zaryab_khan/maira_ws/generated/rgbd_any_tool_grasp_demo")
GENERATED_URDF = Path("/home/zaryab_khan/maira_ws/generated/maira_rg6_reference_project.rgbd_grasp_test.urdf")
POSE_TOPIC = "/world/empty/pose/info"
GRIPPER_TOPIC = "/rg6_reference_controller/commands"
REQUEST_LABEL = "any"
TOOL_MODEL = "screwdriver_grasp_green"
TOOL_CENTER_Z = 0.765
OBSERVATION_TARGET = np.array([0.46, 0.0, 0.98], dtype=float)
OBSERVATION_X_AXIS = np.array([1.0, 0.0, 0.0], dtype=float)
PREGRASP_HEIGHT = 0.11
DESCEND_HEIGHT = 0.0
RETREAT_HEIGHT = 0.17
MOVE_SETTLE_SEC = 1.2
DESCEND_SETTLE_SEC = 1.5
GRIPPER_SETTLE_SEC = 1.5
JOINT_REACHED_TOL = 0.05
POSE_REACHED_TOL = 0.04
DETECTION_SCORE_MIN = 0.28
DETECTION_WINDOW_SEC = 2.0
DETECTION_MIN_SAMPLES = 5
POINT_STD_MAX = 0.025
POINT_SPAN_MAX = 0.06
SUCCESS_Z_DELTA = 0.03
GRIPPER_ASSOCIATION_DIST = 0.14
CLOSE_VALUE = 1.32
OPEN_COMMAND_REPEATS = 4
WORLD_FRAMES = {"world", "maira7M_root_link"}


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
        object_name=TOOL_MODEL,
        object_center=(float(center[0]), float(center[1]), float(center[2])),
        yaw_deg=yaw_deg,
        approach_height=approach_height,
        grasp_height=grasp_height,
        retreat_height=retreat_height,
        table_top_z=TABLE_TOP_Z,
        min_table_clearance=0.015,
    )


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


@dataclass
class StableObservation:
    frame_id: str
    score_mean: float
    score_min: float
    raw_points: list[list[float]]
    xy_mean: list[float]
    xy_std: list[float]
    span_xy: list[float]
    motion_point: list[float]
    detected_label: str
    detected_score: float
    bbox_center: list[float]
    bbox_size: list[float]
    localization_mode: str


class RgbdAnyToolGraspNode(Node):
    def __init__(self) -> None:
        super().__init__("rgbd_any_tool_grasp_demo")
        self.bridge = CvBridge()
        self.latest_joint_state: Optional[JointState] = None
        self.latest_images: dict[str, Image] = {}
        self.latest_depth: Optional[Image] = None
        self.latest_target_detection: Optional[Detection2D] = None
        self.latest_target_point: Optional[PoseStamped] = None
        self.latest_target_label: str = ""
        self.latest_localization_mode: str = ""
        self.detection_window: deque[dict[str, Any]] = deque()
        self.point_window: deque[dict[str, Any]] = deque()
        self.mode_window: deque[dict[str, Any]] = deque()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 20)
        self.create_subscription(Image, "/maira7M_camera/image_raw", self._image_cb("maira"), 10)
        self.create_subscription(Image, "/overview_camera/image_raw", self._image_cb("overview"), 10)
        self.create_subscription(Image, "/tool_debug_image", self._image_cb("tool_debug"), 10)
        self.create_subscription(Image, "/maira7M_camera/depth_image", self._depth_cb, 10)
        self.create_subscription(Detection2D, "/target_tool_detection", self._target_detection_cb, 20)
        self.create_subscription(PoseStamped, "/target_tool_point", self._target_point_cb, 20)
        self.create_subscription(String, "/target_tool_label", self._target_label_cb, 20)
        self.create_subscription(String, "/target_tool_localization_mode", self._localization_mode_cb, 20)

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

    def _depth_cb(self, msg: Image) -> None:
        self.latest_depth = msg

    def _target_detection_cb(self, msg: Detection2D) -> None:
        self.latest_target_detection = msg
        label = ""
        score = 0.0
        if msg.results:
            label = str(msg.results[0].hypothesis.class_id)
            score = float(msg.results[0].hypothesis.score)
        self.detection_window.append(
            {
                "stamp": time.time(),
                "score": score,
                "label": label,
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

    def _target_label_cb(self, msg: String) -> None:
        self.latest_target_label = msg.data.strip()

    def _localization_mode_cb(self, msg: String) -> None:
        self.latest_localization_mode = msg.data.strip()
        self.mode_window.append({"stamp": time.time(), "mode": self.latest_localization_mode})
        self._trim_window(self.mode_window)

    @staticmethod
    def _trim_window(window: deque[dict[str, Any]]) -> None:
        cutoff = time.time() - DETECTION_WINDOW_SEC
        while window and window[0]["stamp"] < cutoff:
            window.popleft()

    def wait_for_streams(self, timeout_sec: float = 30.0) -> None:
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

    def publish_gripper(self, value: float, repeats: int = OPEN_COMMAND_REPEATS) -> None:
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

    def save_depth_snapshot(self, stem: str) -> dict[str, Any]:
        if self.latest_depth is None:
            return {"available": False}
        depth = self.bridge.imgmsg_to_cv2(self.latest_depth, desired_encoding="passthrough")
        depth_arr = np.asarray(depth)
        if depth_arr.ndim != 2:
            return {"available": False, "reason": f"unexpected_depth_shape={depth_arr.shape}"}
        if np.issubdtype(depth_arr.dtype, np.integer):
            depth_m = depth_arr.astype(np.float32) / 1000.0
        else:
            depth_m = depth_arr.astype(np.float32)
        valid = np.isfinite(depth_m) & (depth_m > 0.01) & (depth_m < 5.0)
        if np.any(valid):
            min_val = float(np.min(depth_m[valid]))
            max_val = float(np.max(depth_m[valid]))
            median_val = float(np.median(depth_m[valid]))
        else:
            min_val = max_val = median_val = float("nan")

        output_mm = np.where(valid, np.clip(depth_m * 1000.0, 0.0, 65535.0), 0.0).astype(np.uint16)
        path = OUTPUT_DIR / f"{stem}_depth_mm.png"
        cv2.imwrite(str(path), output_mm)
        return {
            "available": bool(np.any(valid)),
            "path": str(path),
            "encoding": self.latest_depth.encoding,
            "shape": list(depth_arr.shape),
            "valid_ratio": float(np.count_nonzero(valid) / valid.size),
            "min_m": min_val,
            "median_m": median_val,
            "max_m": max_val,
        }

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
            if (
                len(self.detection_window) < DETECTION_MIN_SAMPLES
                or len(self.point_window) < DETECTION_MIN_SAMPLES
                or len(self.mode_window) < DETECTION_MIN_SAMPLES
            ):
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

            raw_pose = PoseStamped()
            raw_pose.header.frame_id = self.point_window[-1]["frame_id"]
            raw_pose.pose.position.x = float(np.mean(points[:, 0]))
            raw_pose.pose.position.y = float(np.mean(points[:, 1]))
            raw_pose.pose.position.z = float(np.mean(points[:, 2]))
            raw_pose.pose.orientation.w = 1.0
            world_pose = self.transform_pose_to_world(raw_pose)

            labels = [entry["label"] for entry in self.detection_window if entry["label"]]
            label = Counter(labels).most_common(1)[0][0] if labels else self.latest_target_label
            modes = [entry["mode"] for entry in self.mode_window if entry["mode"]]
            mode = Counter(modes).most_common(1)[0][0] if modes else self.latest_localization_mode
            last_detection = self.detection_window[-1]
            motion_point = [
                float(world_pose.pose.position.x),
                float(world_pose.pose.position.y),
                TOOL_CENTER_Z,
            ]
            return StableObservation(
                frame_id=raw_pose.header.frame_id,
                score_mean=float(np.mean(scores)),
                score_min=float(min(scores)),
                raw_points=points.tolist(),
                xy_mean=[float(np.mean(xy[:, 0])), float(np.mean(xy[:, 1]))],
                xy_std=[float(xy_std[0]), float(xy_std[1])],
                span_xy=[float(xy_span[0]), float(xy_span[1])],
                motion_point=motion_point,
                detected_label=label,
                detected_score=float(last_detection["score"]),
                bbox_center=list(last_detection["bbox_center"]),
                bbox_size=list(last_detection["bbox_size"]),
                localization_mode=mode,
            )
        raise RuntimeError("Timed out waiting for a stable tool detection and localized point.")

    def record_step(self, name: str, **payload: Any) -> None:
        event = {"step": name, "time_wall": time.time(), **payload}
        self.step_log.append(event)
        json_dump(OUTPUT_DIR / "step_log.json", self.step_log)


def pose_error_for_target(current_transform: np.ndarray, target_position: np.ndarray) -> float:
    return float(np.linalg.norm(current_transform[:3, 3] - target_position))


def run_motion_stage(
    node: RgbdAnyToolGraspNode,
    kinematics: ArmKinematics,
    step_name: str,
    solution: dict[str, Any],
    target_position: np.ndarray,
    duration_sec: float,
    settle_sec: float,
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
        "depth": node.save_depth_snapshot(step_name),
        "live_tool_pose": sample_tool_pose(TOOL_MODEL),
    }
    json_dump(OUTPUT_DIR / f"{step_name}.json", result)
    node.record_step(step_name, **result)
    return result


def write_summary_text(summary: dict[str, Any]) -> None:
    lines = [
        "RGB-D Any-Tool Grasp Demo Summary",
        f"camera_upgrade_success={summary['camera_upgrade_success']}",
        f"rgb_topic_ok={summary['rgb_topic_ok']}",
        f"depth_topic_ok={summary['depth_topic_ok']}",
        f"depth_used_for_localization={summary['depth_used_for_localization']}",
        f"fallback_used={summary['fallback_used']}",
        f"detected_label={summary.get('detected_label')}",
        f"detected_score={summary.get('detected_score')}",
        f"used_detection_for_grasp={summary['used_detection_for_grasp']}",
        f"tool_model_in_scene={summary['tool_model_in_scene']}",
        f"target_point={summary.get('target_point')}",
        f"pregrasp_success={summary.get('pregrasp_success')}",
        f"descend_success={summary.get('descend_success')}",
        f"close_sent={summary.get('close_sent')}",
        f"retreat_success={summary.get('retreat_success')}",
        f"lift_success={summary.get('lift_success')}",
        f"final_result={summary['final_result']}",
    ]
    if "error" in summary:
        lines.append(f"error={summary['error']}")
    if "depth_evidence" in summary:
        lines.append(f"depth_evidence={json.dumps(summary['depth_evidence'])}")
    (OUTPUT_DIR / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not GENERATED_URDF.exists():
        raise FileNotFoundError(f"Missing generated URDF: {GENERATED_URDF}")

    kinematics = ArmKinematics(GENERATED_URDF)
    rclpy.init()
    node = RgbdAnyToolGraspNode()
    summary: dict[str, Any] = {
        "camera_upgrade_success": False,
        "rgb_topic_ok": False,
        "depth_topic_ok": False,
        "depth_used_for_localization": False,
        "fallback_used": False,
        "detected_label": "",
        "detected_score": 0.0,
        "used_detection_for_grasp": False,
        "tool_model_in_scene": TOOL_MODEL,
        "target_point": None,
        "pregrasp_success": False,
        "descend_success": False,
        "close_sent": False,
        "retreat_success": False,
        "lift_success": False,
        "final_result": "failure",
        "generated_urdf": str(GENERATED_URDF),
        "output_dir": str(OUTPUT_DIR),
        "camera_mount": "canonical fixed wrist camera on maira7M_link7 via maira7m_rg6_reference.rgbd_backup_test.urdf.xacro",
        "steps": {},
    }

    try:
        node.wait_for_streams()
        summary["rgb_topic_ok"] = True
        summary["initial_images"] = node.save_images("initial")
        summary["depth_evidence"] = node.save_depth_snapshot("initial")
        summary["depth_topic_ok"] = bool(summary["depth_evidence"].get("available"))
        summary["camera_upgrade_success"] = bool(summary["rgb_topic_ok"] and summary["depth_topic_ok"])
        node.record_step("initial", images=summary["initial_images"], depth=summary["depth_evidence"])

        node.publish_gripper(OPEN_VALUE)
        node.spin_for(0.8)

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
        )
        summary["steps"]["observation_move"] = observation_move
        if observation_move["achieved_pose_error"] > POSE_REACHED_TOL:
            raise RuntimeError("Observation pose did not converge closely enough.")

        node.publish_tool_request(REQUEST_LABEL)
        stable = node.wait_for_stable_target()
        summary["stable_detection"] = asdict(stable)
        summary["detected_label"] = stable.detected_label
        summary["detected_score"] = stable.detected_score
        summary["target_point"] = stable.motion_point
        summary["depth_used_for_localization"] = stable.localization_mode == "depth"
        summary["fallback_used"] = not summary["depth_used_for_localization"]
        summary["used_detection_for_grasp"] = True
        node.record_step("stable_detection", **summary["stable_detection"])

        live_tool_pose = sample_tool_pose(TOOL_MODEL)
        summary["live_tool_pose_after_detection"] = live_tool_pose
        summary["localized_point_xy_error_vs_live_model"] = [
            float(stable.motion_point[0] - float(live_tool_pose["position"][0])),
            float(stable.motion_point[1] - float(live_tool_pose["position"][1])),
        ]

        pick_yaw_deg = choose_pick_yaw_deg(live_tool_pose["orientation_xyzw"])
        request = build_request(np.array(stable.motion_point, dtype=float), pick_yaw_deg, PREGRASP_HEIGHT, DESCEND_HEIGHT, RETREAT_HEIGHT)
        targets, solved = solve_targets(kinematics, node.current_joint_positions(), request)
        summary["pick_request"] = asdict(request)
        summary["pick_targets"] = {name: asdict(target) for name, target in targets.items()}
        summary["pick_solutions"] = {
            name: {k: v for k, v in payload.items() if k not in {"solution", "target_position"}}
            for name, payload in solved.items()
        }
        for name, payload in solved.items():
            if not payload["reachable"]:
                raise RuntimeError(f"{name} target failed reachability checks: {payload['reasons']}")

        pregrasp_result = run_motion_stage(
            node,
            kinematics,
            "pregrasp",
            solved["pregrasp"]["solution"],
            solved["pregrasp"]["target_position"],
            5.0,
            MOVE_SETTLE_SEC,
        )
        summary["steps"]["pregrasp"] = pregrasp_result
        summary["pregrasp_success"] = bool(pregrasp_result["joint_reached"] and pregrasp_result["achieved_pose_error"] <= POSE_REACHED_TOL)
        if not summary["pregrasp_success"]:
            raise RuntimeError("Pregrasp stage did not converge closely enough.")

        descend_result = run_motion_stage(
            node,
            kinematics,
            "descend",
            solved["descend"]["solution"],
            solved["descend"]["target_position"],
            3.5,
            DESCEND_SETTLE_SEC,
        )
        summary["steps"]["descend"] = descend_result
        summary["descend_success"] = bool(descend_result["joint_reached"] and descend_result["achieved_pose_error"] <= POSE_REACHED_TOL)
        if not summary["descend_success"]:
            raise RuntimeError("Descend stage did not converge closely enough.")

        node.publish_gripper(CLOSE_VALUE)
        node.spin_for(GRIPPER_SETTLE_SEC)
        close_result = {
            "status": "command_sent",
            "close_value": CLOSE_VALUE,
            "rg6_joint": node.current_rg6_joint(),
            "images": node.save_images("close"),
            "depth": node.save_depth_snapshot("close"),
        }
        json_dump(OUTPUT_DIR / "close.json", close_result)
        node.record_step("close", **close_result)
        summary["steps"]["close"] = close_result
        summary["close_sent"] = True

        retreat_result = run_motion_stage(
            node,
            kinematics,
            "retreat",
            solved["retreat"]["solution"],
            solved["retreat"]["target_position"],
            4.5,
            MOVE_SETTLE_SEC,
        )
        summary["steps"]["retreat"] = retreat_result
        summary["retreat_success"] = bool(retreat_result["joint_reached"] and retreat_result["achieved_pose_error"] <= POSE_REACHED_TOL)
        if not summary["retreat_success"]:
            raise RuntimeError("Retreat stage did not converge closely enough.")

        live_tool_after_lift = sample_tool_pose(TOOL_MODEL)
        retreat_pose = kinematics.fk(node.current_joint_positions())
        tool_z_before = float(live_tool_pose["position"][2])
        tool_z_after = float(live_tool_after_lift["position"][2])
        tool_to_gripper_distance = float(
            np.linalg.norm(np.array(live_tool_after_lift["position"], dtype=float) - retreat_pose[:3, 3])
        )
        lift_check = {
            "tool_pose_before": live_tool_pose,
            "tool_pose_after_lift": live_tool_after_lift,
            "tool_z_before": tool_z_before,
            "tool_z_after": tool_z_after,
            "tool_z_delta": tool_z_after - tool_z_before,
            "tool_to_gripper_distance": tool_to_gripper_distance,
            "lifted": bool(tool_z_after > (TABLE_TOP_Z + SUCCESS_Z_DELTA)),
            "associated_with_gripper": bool(tool_to_gripper_distance <= GRIPPER_ASSOCIATION_DIST),
        }
        lift_check["pick_succeeded"] = bool(lift_check["lifted"] and lift_check["associated_with_gripper"])
        summary["lift_check"] = lift_check
        summary["lift_success"] = bool(lift_check["pick_succeeded"])
        node.record_step("lift_check", **lift_check)
        summary["final_result"] = "success" if summary["lift_success"] else "grasp_attempt_failed_no_lift"
        return 0 if summary["lift_success"] else 1
    except Exception as exc:
        summary["error"] = str(exc)
        if summary["used_detection_for_grasp"]:
            summary["final_result"] = "grasp_attempt_failed"
        elif summary["detected_label"]:
            summary["final_result"] = "localized_but_unexecuted"
        else:
            summary["final_result"] = "startup_or_perception_failed"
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
