#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import subprocess
import time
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
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from std_msgs.msg import Float64MultiArray
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from path_planning_core import ARM_JOINTS, OPEN_VALUE, pose_summary


WORKSPACE_DIR = Path("/home/zaryab_khan/maira_ws")
EVIDENCE_DIR = WORKSPACE_DIR / "generated" / "rgbd_grasp_iteration"
GENERATED_URDF = WORKSPACE_DIR / "generated" / "maira_rg6_reference_project.rgbd_grasp_test.urdf"
POSE_TOPIC = "/world/empty/pose/info"
POINT_CLOUD_TOPIC = "/maira7M_camera/points"
GRIPPER_TOPIC = "/rg6_reference_controller/commands"
TOOL_MODEL = "screwdriver_grasp_green"
TOOL_CENTER_Z = 0.765
TABLE_TOP_Z = 0.75
SUCCESS_Z_DELTA = 0.02
GRIPPER_ASSOCIATION_DIST = 0.15
JOINT_REACHED_TOL = 0.05
POSE_REACHED_TOL = 0.04
CLOSE_VALUE = 1.32
WORLD_FRAMES = {"world", "maira7M_root_link"}


def json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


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


def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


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


def pose_error_for_target(current_transform: np.ndarray, target_position: np.ndarray) -> float:
    return float(np.linalg.norm(current_transform[:3, 3] - target_position))


def pretty_summary(title: str, payload: dict[str, Any]) -> str:
    lines = [title]
    for key, value in payload.items():
        if isinstance(value, (dict, list)):
            lines.append(f"{key}={json.dumps(value)}")
        else:
            lines.append(f"{key}={value}")
    return "\n".join(lines) + "\n"


@dataclass
class CameraEvidence:
    rgb_topic_ok: bool
    depth_topic_ok: bool
    point_cloud_topic_ok: bool
    camera_info_ok: bool
    depth_values_usable: bool
    rgb_image_path: str
    overview_image_path: str
    depth_visualization_path: str
    camera_info: dict[str, Any]
    depth_stats: dict[str, Any]
    point_cloud_stats: dict[str, Any]


class RgbdIterationNode(Node):
    def __init__(self) -> None:
        super().__init__("rgbd_iteration_node")
        self.bridge = CvBridge()
        self.latest_joint_state: Optional[JointState] = None
        self.latest_images: dict[str, Image] = {}
        self.latest_depth: Optional[Image] = None
        self.latest_camera_info: Optional[CameraInfo] = None
        self.latest_point_cloud: Optional[PointCloud2] = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 20)
        self.create_subscription(Image, "/maira7M_camera/image_raw", self._image_cb("maira"), 10)
        self.create_subscription(Image, "/overview_camera/image_raw", self._image_cb("overview"), 10)
        self.create_subscription(Image, "/maira7M_camera/depth_image", self._depth_cb, 10)
        self.create_subscription(CameraInfo, "/maira7M_camera/camera_info", self._camera_info_cb, 10)
        self.create_subscription(PointCloud2, POINT_CLOUD_TOPIC, self._point_cloud_cb, 10)

        self.gripper_pub = self.create_publisher(Float64MultiArray, GRIPPER_TOPIC, 10)
        self.arm_action = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")

    def _joint_state_cb(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def _image_cb(self, key: str):
        def callback(msg: Image) -> None:
            self.latest_images[key] = msg

        return callback

    def _depth_cb(self, msg: Image) -> None:
        self.latest_depth = msg

    def _camera_info_cb(self, msg: CameraInfo) -> None:
        self.latest_camera_info = msg

    def _point_cloud_cb(self, msg: PointCloud2) -> None:
        self.latest_point_cloud = msg

    def spin_for(self, duration_sec: float) -> None:
        deadline = time.time() + duration_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)

    def wait_for_camera(self, timeout_sec: float = 20.0) -> None:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
            if (
                "maira" in self.latest_images
                and "overview" in self.latest_images
                and self.latest_depth is not None
                and self.latest_camera_info is not None
                and self.latest_point_cloud is not None
            ):
                return
        raise RuntimeError("Timed out waiting for RGB-D camera streams.")

    def wait_for_motion_ready(self, timeout_sec: float = 25.0) -> None:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
            if self.latest_joint_state is not None and self.arm_action.wait_for_server(timeout_sec=0.2):
                return
        raise RuntimeError("Timed out waiting for arm action server or joint states.")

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

    def save_color_image(self, key: str, path: Path) -> str:
        msg = self.latest_images[key]
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"Failed to save image to {path}")
        return str(path)

    def depth_snapshot(self, stem: str) -> dict[str, Any]:
        if self.latest_depth is None:
            return {"available": False}
        depth = self.bridge.imgmsg_to_cv2(self.latest_depth, desired_encoding="passthrough")
        depth_arr = np.asarray(depth)
        if depth_arr.ndim != 2:
            return {"available": False, "reason": f"unexpected_depth_shape={list(depth_arr.shape)}"}
        if np.issubdtype(depth_arr.dtype, np.integer):
            depth_m = depth_arr.astype(np.float32) / 1000.0
        else:
            depth_m = depth_arr.astype(np.float32)
        valid = np.isfinite(depth_m) & (depth_m > 0.02) & (depth_m < 5.0)
        center_y = depth_m.shape[0] // 2
        center_x = depth_m.shape[1] // 2
        roi = depth_m[max(0, center_y - 20) : center_y + 20, max(0, center_x - 20) : center_x + 20]
        roi_valid = np.isfinite(roi) & (roi > 0.02) & (roi < 5.0)
        stats = {
            "available": bool(np.any(valid)),
            "encoding": self.latest_depth.encoding,
            "shape": list(depth_arr.shape),
            "dtype": str(depth_arr.dtype),
            "valid_ratio": float(np.count_nonzero(valid) / valid.size),
            "center_patch_valid_ratio": float(np.count_nonzero(roi_valid) / max(1, roi_valid.size)),
            "min_m": float(np.min(depth_m[valid])) if np.any(valid) else None,
            "median_m": float(np.median(depth_m[valid])) if np.any(valid) else None,
            "max_m": float(np.max(depth_m[valid])) if np.any(valid) else None,
            "center_patch_median_m": float(np.median(roi[roi_valid])) if np.any(roi_valid) else None,
        }

        vis_path = EVIDENCE_DIR / f"{stem}_depth_mm.png"
        output_mm = np.where(valid, np.clip(depth_m * 1000.0, 0.0, 65535.0), 0.0).astype(np.uint16)
        cv2.imwrite(str(vis_path), output_mm)
        stats["path"] = str(vis_path)
        return stats

    def point_cloud_stats(self) -> dict[str, Any]:
        if self.latest_point_cloud is None:
            return {"available": False}
        msg = self.latest_point_cloud
        return {
            "available": True,
            "frame_id": msg.header.frame_id,
            "height": int(msg.height),
            "width": int(msg.width),
            "point_step": int(msg.point_step),
            "row_step": int(msg.row_step),
            "is_dense": bool(msg.is_dense),
            "data_size": len(msg.data),
        }

    def camera_info_dict(self) -> dict[str, Any]:
        if self.latest_camera_info is None:
            return {"available": False}
        msg = self.latest_camera_info
        return {
            "available": True,
            "frame_id": msg.header.frame_id,
            "height": int(msg.height),
            "width": int(msg.width),
            "distortion_model": msg.distortion_model,
            "k": list(msg.k),
            "p": list(msg.p),
        }

    def collect_camera_evidence(self, stem: str) -> CameraEvidence:
        rgb_path = self.save_color_image("maira", EVIDENCE_DIR / f"{stem}_wrist_rgb.png")
        overview_path = self.save_color_image("overview", EVIDENCE_DIR / f"{stem}_overview_rgb.png")
        depth_stats = self.depth_snapshot(stem)
        pc_stats = self.point_cloud_stats()
        info = self.camera_info_dict()
        return CameraEvidence(
            rgb_topic_ok="maira" in self.latest_images,
            depth_topic_ok=self.latest_depth is not None,
            point_cloud_topic_ok=bool(pc_stats.get("available")),
            camera_info_ok=bool(info.get("available")),
            depth_values_usable=bool(depth_stats.get("available")) and float(depth_stats.get("valid_ratio", 0.0)) > 0.01,
            rgb_image_path=rgb_path,
            overview_image_path=overview_path,
            depth_visualization_path=str(depth_stats.get("path", "")),
            camera_info=info,
            depth_stats=depth_stats,
            point_cloud_stats=pc_stats,
        )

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


def run_motion_stage(
    node: RgbdIterationNode,
    kinematics,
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
    return {
        "action": action,
        "joint_reached": joint_reached,
        "target_position": [float(v) for v in target_position],
        "target_joints": [round(float(v), 6) for v in solution["joints"]],
        "achieved_pose": pose_summary(current_transform),
        "achieved_pose_error": pose_error_for_target(current_transform, target_position),
        "rg6_joint": node.current_rg6_joint(),
        "rgb_image": node.save_color_image("maira", EVIDENCE_DIR / f"{step_name}_wrist_rgb.png"),
        "overview_image": node.save_color_image("overview", EVIDENCE_DIR / f"{step_name}_overview_rgb.png"),
        "depth": node.depth_snapshot(step_name),
    }


def sample_tool_pose(samples: int = 2, delay_sec: float = 0.25) -> dict[str, Any]:
    poses = []
    for _ in range(samples):
        world = capture_world_poses()
        if TOOL_MODEL not in world:
            raise RuntimeError(f"Live Gazebo pose stream did not contain entity '{TOOL_MODEL}'.")
        poses.append(world[TOOL_MODEL])
        time.sleep(delay_sec)
    return poses[-1]


def pick_lift_metrics(tool_pose_before: dict[str, Any], tool_pose_after: dict[str, Any], gripper_pose: np.ndarray) -> dict[str, Any]:
    tool_z_before = float(tool_pose_before["position"][2])
    tool_z_after = float(tool_pose_after["position"][2])
    tool_to_gripper_distance = float(
        np.linalg.norm(np.array(tool_pose_after["position"], dtype=float) - gripper_pose[:3, 3])
    )
    lifted = bool((tool_z_after - tool_z_before) >= SUCCESS_Z_DELTA)
    associated = bool(tool_to_gripper_distance <= GRIPPER_ASSOCIATION_DIST)
    return {
        "tool_pose_before": tool_pose_before,
        "tool_pose_after": tool_pose_after,
        "tool_z_before": tool_z_before,
        "tool_z_after": tool_z_after,
        "tool_z_delta": tool_z_after - tool_z_before,
        "tool_to_gripper_distance": tool_to_gripper_distance,
        "lifted": lifted,
        "associated_with_gripper": associated,
        "pick_succeeded": bool(lifted and associated),
    }


def ensure_evidence_dir() -> None:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def save_json_and_text(json_path: Path, txt_path: Path, title: str, payload: dict[str, Any]) -> None:
    json_dump(json_path, payload)
    write_text(txt_path, pretty_summary(title, payload))


def record_final_summary(payload: dict[str, Any]) -> None:
    save_json_and_text(
        EVIDENCE_DIR / "final_summary.json",
        EVIDENCE_DIR / "final_summary.txt",
        "RGB-D Grasp Iteration Final Summary",
        payload,
    )

