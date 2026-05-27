#!/usr/bin/env python3
from __future__ import annotations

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
from geometry_msgs.msg import Pose, PoseStamped, Quaternion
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


OUTPUT_DIR = Path("/home/zaryab_khan/maira_ws/generated/single_pick_place_demo")
GENERATED_URDF = Path("/home/zaryab_khan/maira_ws/generated/maira_rg6_reference_project.path_backup_test.urdf")
GRIPPER_TOPIC = "/rg6_reference_controller/commands"
POSE_TOPIC = "/world/empty/pose/info"
TARGET_LABEL = "screwdriver"
TARGET_MODEL = "screwdriver_grasp"
TOOL_CENTER_Z = 0.765
PLACE_CENTER = np.array([0.52, -0.18, TOOL_CENTER_Z], dtype=float)
PLACE_YAW_DEG = 0.0
STAGING_TARGET = np.array([0.46, 0.0, 0.98], dtype=float)
STAGING_X_AXIS = np.array([1.0, 0.0, 0.0], dtype=float)
PICK_APPROACH_HEIGHT = 0.11
PICK_GRASP_HEIGHT = 0.0
PICK_RETREAT_HEIGHT = 0.17
PLACE_APPROACH_HEIGHT = 0.12
PLACE_GRASP_HEIGHT = 0.0
PLACE_RETREAT_HEIGHT = 0.18
MOVE_SETTLE_SEC = 1.0
DESCEND_SETTLE_SEC = 1.5
GRIPPER_SETTLE_SEC = 1.5
JOINT_REACHED_TOL = 0.05
POSE_REACHED_TOL = 0.04
DETECTION_SCORE_MIN = 0.35
DETECTION_WINDOW_SEC = 2.0
DETECTION_MIN_SAMPLES = 5
POINT_STD_MAX = 0.02
POINT_SPAN_MAX = 0.05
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


class PickPlaceDemoNode(Node):
    def __init__(self) -> None:
        super().__init__("single_tool_pick_place_demo")
        self.bridge = CvBridge()
        self.latest_joint_state: Optional[JointState] = None
        self.latest_images: dict[str, Image] = {}
        self.latest_detection: Optional[Detection2D] = None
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
        self.latest_detection = msg
        score = max((float(result.hypothesis.score) for result in msg.results), default=0.0)
        self.detection_window.append(
            {
                "stamp": time.time(),
                "score": score,
                "bbox_center": [float(msg.bbox.center.position.x), float(msg.bbox.center.position.y)],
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
            if self.latest_joint_state is not None and "maira" in self.latest_images and "overview" in self.latest_images:
                if self.arm_action.wait_for_server(timeout_sec=0.2):
                    return
        raise RuntimeError("Timed out waiting for joint states, camera images, or arm action server.")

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
            cv2.imwrite(str(path), image)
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

            raw_pose = PoseStamped()
            raw_pose.header.frame_id = self.point_window[-1]["frame_id"]
            raw_pose.pose.position.x = float(points[-1, 0])
            raw_pose.pose.position.y = float(points[-1, 1])
            raw_pose.pose.position.z = float(points[-1, 2])
            raw_pose.pose.orientation.w = 1.0
            world_pose = self.transform_pose_to_world(raw_pose)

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
            )
        raise RuntimeError("Timed out waiting for stable screwdriver detection and localized point.")

    def record_step(self, name: str, **payload: Any) -> None:
        event = {"step": name, "time_wall": time.time(), **payload}
        self.step_log.append(event)
        json_dump(OUTPUT_DIR / "step_log.json", self.step_log)


def pose_error_for_target(current_transform: np.ndarray, target_position: np.ndarray) -> float:
    return float(np.linalg.norm(current_transform[:3, 3] - target_position))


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


def build_request(name: str, center: np.ndarray, yaw_deg: float, approach_height: float, grasp_height: float, retreat_height: float) -> ObjectTargetRequest:
    return ObjectTargetRequest(
        object_name=name,
        object_center=(float(center[0]), float(center[1]), float(center[2])),
        yaw_deg=yaw_deg,
        approach_height=approach_height,
        grasp_height=grasp_height,
        retreat_height=retreat_height,
        table_top_z=TABLE_TOP_Z,
        min_table_clearance=0.015,
    )


def solve_targets(
    kinematics: ArmKinematics,
    seed: np.ndarray,
    request: ObjectTargetRequest,
    allow_descend_near_table: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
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
        ok, reasons = classify_stage(solution, target_position, allow_near_table=(allow_descend_near_table and name == "descend"))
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


def run_motion_stage(
    node: PickPlaceDemoNode,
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
    images = node.save_images(step_name)
    result = {
        "action": action,
        "joint_reached": joint_reached,
        "target_position": [float(v) for v in target_position],
        "target_joints": [round(float(v), 6) for v in solution["joints"]],
        "achieved_pose": pose_summary(current_transform),
        "achieved_pose_error": pose_error,
        "rg6_joint": node.current_rg6_joint(),
        "images": images,
    }
    node.record_step(step_name, **result)
    return result


def write_summary_text(summary: dict[str, Any]) -> None:
    lines = [
        "Single Tool Pick-and-Place Demo Summary",
        f"target_label={summary['target_label']}",
        f"target_model={summary['target_model']}",
        f"result={summary['result']}",
    ]
    stable = summary.get("stable_detection")
    if stable:
        lines.append(
            "stable_detection="
            f"frame={stable['frame_id']} score_min={stable['score_min']:.3f} "
            f"xy_mean={stable['xy_mean']} motion_point={stable['motion_point']}"
        )
    for step_name, step in summary.get("steps", {}).items():
        if "joint_reached" in step:
            lines.append(
                f"{step_name}: joint_reached={step['joint_reached']} "
                f"pose_error={step.get('achieved_pose_error')} status={step['action'].get('status')}"
            )
        elif "status" in step:
            lines.append(f"{step_name}: status={step['status']}")
    if "lift_check" in summary:
        lift = summary["lift_check"]
        lines.append(
            f"lift_check=lifted={lift['lifted']} z_before={lift['tool_z_before']:.6f} "
            f"z_after={lift['tool_z_after']:.6f} gripper_distance={lift['tool_to_gripper_distance']:.6f}"
        )
    if "release_check" in summary:
        release = summary["release_check"]
        lines.append(
            f"release_check=placed={release['placed_near_target']} released={release['released_from_gripper']} "
            f"distance_to_place={release['distance_to_place']:.6f}"
        )
    (OUTPUT_DIR / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not GENERATED_URDF.exists():
        raise FileNotFoundError(f"Missing generated URDF: {GENERATED_URDF}")

    kinematics = ArmKinematics(GENERATED_URDF)
    rclpy.init()
    node = PickPlaceDemoNode()
    summary: dict[str, Any] = {
        "target_label": TARGET_LABEL,
        "target_model": TARGET_MODEL,
        "generated_urdf": str(GENERATED_URDF),
        "output_dir": str(OUTPUT_DIR),
        "camera_mount": "canonical fixed wrist camera on maira7M_link7",
        "steps": {},
        "result": "failure",
    }

    try:
        node.wait_for_streams()
        summary["scene_initial_images"] = node.save_images("scene_initial")
        node.publish_gripper(OPEN_VALUE)
        node.spin_for(0.8)

        staging_solution = kinematics.solve_pose(STAGING_TARGET, STAGING_X_AXIS, TOPDOWN_Z_AXIS, node.current_joint_positions())
        staging_ok, staging_reasons = classify_pose_solution(staging_solution, STAGING_TARGET)
        summary["staging_plan"] = {
            "reachable": staging_ok,
            "reasons": staging_reasons,
            "target_position": [float(v) for v in STAGING_TARGET],
            "fk": pose_summary(staging_solution["transform"]),
        }
        if not staging_ok:
            raise RuntimeError(f"Failed to solve staging pose: {staging_reasons}")

        stage_result = run_motion_stage(node, kinematics, "stage_home", staging_solution, STAGING_TARGET, 6.0, MOVE_SETTLE_SEC)
        summary["steps"]["stage_home"] = stage_result
        if (not stage_result["joint_reached"]) or stage_result["achieved_pose_error"] > POSE_REACHED_TOL:
            raise RuntimeError("Staging pose did not converge closely enough.")

        node.publish_tool_request(TARGET_LABEL)
        stable = node.wait_for_stable_target()
        summary["stable_detection"] = asdict(stable)
        node.record_step("stable_detection", **summary["stable_detection"])

        live_tool_before = sample_tool_pose(TARGET_MODEL)
        pick_center = np.array(stable.motion_point, dtype=float)
        summary["live_tool_pose_before"] = live_tool_before
        summary["pick_center_from_perception"] = pick_center.tolist()
        summary["pick_center_xy_error_vs_live_model"] = [
            float(pick_center[0] - float(live_tool_before["position"][0])),
            float(pick_center[1] - float(live_tool_before["position"][1])),
        ]

        pick_yaw_deg = choose_pick_yaw_deg(live_tool_before["orientation_xyzw"])
        pick_request = build_request(
            TARGET_MODEL,
            pick_center,
            pick_yaw_deg,
            PICK_APPROACH_HEIGHT,
            PICK_GRASP_HEIGHT,
            PICK_RETREAT_HEIGHT,
        )
        pick_targets, pick_solved = solve_targets(kinematics, node.current_joint_positions(), pick_request, True)
        summary["pick_request"] = asdict(pick_request)
        summary["pick_targets"] = {name: asdict(target) for name, target in pick_targets.items()}
        summary["pick_solutions"] = {name: {k: v for k, v in payload.items() if k not in {"solution", "target_position"}} for name, payload in pick_solved.items()}
        for name, payload in pick_solved.items():
            if not payload["reachable"]:
                raise RuntimeError(f"Pick {name} target failed reachability checks: {payload['reasons']}")

        for step_name, duration, settle in (
            ("pick_pregrasp", 5.0, MOVE_SETTLE_SEC),
            ("pick_descend", 3.5, DESCEND_SETTLE_SEC),
        ):
            key = step_name.replace("pick_", "")
            result = run_motion_stage(node, kinematics, step_name, pick_solved[key]["solution"], pick_solved[key]["target_position"], duration, settle)
            summary["steps"][step_name] = result
            if (not result["joint_reached"]) or result["achieved_pose_error"] > POSE_REACHED_TOL:
                raise RuntimeError(f"{step_name} did not reach the commanded state closely enough.")

        node.publish_gripper(CLOSE_VALUE)
        node.spin_for(GRIPPER_SETTLE_SEC)
        close_result = {
            "status": "command_sent",
            "close_value": CLOSE_VALUE,
            "rg6_joint": node.current_rg6_joint(),
            "images": node.save_images("pick_close"),
        }
        node.record_step("pick_close", **close_result)
        summary["steps"]["pick_close"] = close_result

        retreat_result = run_motion_stage(
            node,
            kinematics,
            "pick_retreat",
            pick_solved["retreat"]["solution"],
            pick_solved["retreat"]["target_position"],
            4.5,
            MOVE_SETTLE_SEC,
        )
        summary["steps"]["pick_retreat"] = retreat_result
        if (not retreat_result["joint_reached"]) or retreat_result["achieved_pose_error"] > POSE_REACHED_TOL:
            raise RuntimeError("pick_retreat did not reach the commanded state closely enough.")

        live_tool_after_lift = sample_tool_pose(TARGET_MODEL)
        retreat_pose = kinematics.fk(node.current_joint_positions())
        tool_z_before = float(live_tool_before["position"][2])
        tool_z_after = float(live_tool_after_lift["position"][2])
        tool_to_gripper_distance = float(
            np.linalg.norm(np.array(live_tool_after_lift["position"], dtype=float) - retreat_pose[:3, 3])
        )
        lift_check = {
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
        node.record_step("lift_check", **lift_check)
        if not lift_check["pick_succeeded"]:
            raise RuntimeError(
                "Pick failed: object was not lifted and associated with the gripper after retreat."
            )

        place_request = build_request(
            "place_pose",
            PLACE_CENTER,
            PLACE_YAW_DEG,
            PLACE_APPROACH_HEIGHT,
            PLACE_GRASP_HEIGHT,
            PLACE_RETREAT_HEIGHT,
        )
        place_targets, place_solved = solve_targets(kinematics, node.current_joint_positions(), place_request, True)
        summary["place_request"] = asdict(place_request)
        summary["place_targets"] = {name: asdict(target) for name, target in place_targets.items()}
        summary["place_solutions"] = {name: {k: v for k, v in payload.items() if k not in {"solution", "target_position"}} for name, payload in place_solved.items()}
        for name, payload in place_solved.items():
            if not payload["reachable"]:
                raise RuntimeError(f"Place {name} target failed reachability checks: {payload['reasons']}")

        for step_name, duration, settle in (
            ("place_pregrasp", 5.0, MOVE_SETTLE_SEC),
            ("place_descend", 3.5, DESCEND_SETTLE_SEC),
        ):
            key = step_name.replace("place_", "")
            result = run_motion_stage(node, kinematics, step_name, place_solved[key]["solution"], place_solved[key]["target_position"], duration, settle)
            summary["steps"][step_name] = result
            if (not result["joint_reached"]) or result["achieved_pose_error"] > POSE_REACHED_TOL:
                raise RuntimeError(f"{step_name} did not reach the commanded state closely enough.")

        node.publish_gripper(OPEN_VALUE)
        node.spin_for(GRIPPER_SETTLE_SEC)
        open_result = {
            "status": "command_sent",
            "open_value": OPEN_VALUE,
            "rg6_joint": node.current_rg6_joint(),
            "images": node.save_images("place_open"),
        }
        node.record_step("place_open", **open_result)
        summary["steps"]["place_open"] = open_result

        place_retreat_result = run_motion_stage(
            node,
            kinematics,
            "place_retreat",
            place_solved["retreat"]["solution"],
            place_solved["retreat"]["target_position"],
            4.5,
            MOVE_SETTLE_SEC,
        )
        summary["steps"]["place_retreat"] = place_retreat_result
        if (not place_retreat_result["joint_reached"]) or place_retreat_result["achieved_pose_error"] > POSE_REACHED_TOL:
            raise RuntimeError("place_retreat did not reach the commanded state closely enough.")

        live_tool_after_release = sample_tool_pose(TARGET_MODEL)
        retreat_pose_after_release = kinematics.fk(node.current_joint_positions())
        release_check = {
            "tool_pose_after_release": live_tool_after_release,
            "distance_to_place": float(
                np.linalg.norm(np.array(live_tool_after_release["position"], dtype=float) - PLACE_CENTER)
            ),
            "distance_to_gripper_after_release": float(
                np.linalg.norm(np.array(live_tool_after_release["position"], dtype=float) - retreat_pose_after_release[:3, 3])
            ),
        }
        release_check["placed_near_target"] = bool(release_check["distance_to_place"] <= 0.08)
        release_check["released_from_gripper"] = bool(release_check["distance_to_gripper_after_release"] > GRIPPER_ASSOCIATION_DIST)
        summary["release_check"] = release_check
        node.record_step("release_check", **release_check)

        summary["result"] = "success" if (release_check["placed_near_target"] and release_check["released_from_gripper"]) else "partial_failure"
        return 0 if summary["result"] == "success" else 1
    except Exception as exc:
        summary["error"] = str(exc)
        if "lift_check" in summary:
            summary["result"] = "pick_failed_after_execution"
        elif "stable_detection" in summary:
            summary["result"] = "motion_or_grasp_failed"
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
