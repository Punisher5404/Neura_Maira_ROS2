#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import rclpy
import xacro
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from cv_bridge import CvBridge
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectoryPoint
from vision_msgs.msg import Detection2DArray

from path_planning_core import ARM_JOINTS, OPEN_VALUE, TOPDOWN_Z_AXIS, ArmKinematics, classify_pose_solution, json_dump


WORKSPACE_DIR = Path("/home/zaryab_khan/maira_ws")
OUTPUT_ROOT = WORKSPACE_DIR / "generated" / "vision_model_debug_suite"
GENERATED_URDF = WORKSPACE_DIR / "generated" / "maira_rg6_reference_project.vision_debug_case_a.urdf"
CANONICAL_XACRO = WORKSPACE_DIR / "src" / "maira7m_custom" / "urdf" / "maira7m_rg6_reference.camera_backup_test.urdf.xacro"
POSE_TOPIC = "/world/empty/pose/info"
DETECTION_WINDOW_SEC = 2.5
STREAM_TIMEOUT_SEC = 35.0
SIM_STARTUP_SEC = 12.0
MOVE_DURATION_SEC = 4.0
MOVE_SETTLE_SEC = 1.5
JOINT_REACHED_TOL = 0.06
TOOL_REQUEST_REPEATS = 5


@dataclass(frozen=True)
class VisionCase:
    name: str
    sim_runner: Path
    world: Path
    model_variant: str
    live_tool_entity: Optional[str]
    table_present: bool
    screwdriver_color_changed: bool
    gripper_intentionally_in_view: bool
    observation_target: tuple[float, float, float]
    description: str


CASES = [
    VisionCase(
        name="case_a",
        sim_runner=WORKSPACE_DIR / "scripts" / "run_saved_maira_rg6_reference_project_vision_debug_case_a.sh",
        world=WORKSPACE_DIR / "worlds" / "maira_rg6_mount_world.vision_debug_case_a.sdf",
        model_variant="screwdriver_grasp_orange",
        live_tool_entity="screwdriver_grasp_orange",
        table_present=False,
        screwdriver_color_changed=True,
        gripper_intentionally_in_view=False,
        observation_target=(0.46, 0.00, 0.98),
        description="Isolated orange screwdriver on a narrow pedestal, no table.",
    ),
    VisionCase(
        name="case_b",
        sim_runner=WORKSPACE_DIR / "scripts" / "run_saved_maira_rg6_reference_project_vision_debug_case_b.sh",
        world=WORKSPACE_DIR / "worlds" / "maira_rg6_mount_world.vision_debug_case_b.sdf",
        model_variant="screwdriver_grasp_orange",
        live_tool_entity="screwdriver_grasp_orange",
        table_present=True,
        screwdriver_color_changed=True,
        gripper_intentionally_in_view=False,
        observation_target=(0.46, 0.00, 0.98),
        description="Orange screwdriver on the table with the canonical background.",
    ),
    VisionCase(
        name="case_c",
        sim_runner=WORKSPACE_DIR / "scripts" / "run_saved_maira_rg6_reference_project_vision_debug_case_c.sh",
        world=WORKSPACE_DIR / "worlds" / "maira_rg6_mount_world.vision_debug_case_c.sdf",
        model_variant="screwdriver_grasp",
        live_tool_entity="screwdriver_grasp",
        table_present=True,
        screwdriver_color_changed=False,
        gripper_intentionally_in_view=False,
        observation_target=(0.46, 0.00, 0.98),
        description="Default screwdriver appearance on the table.",
    ),
    VisionCase(
        name="case_d",
        sim_runner=WORKSPACE_DIR / "scripts" / "run_saved_maira_rg6_reference_project_vision_debug_case_d.sh",
        world=WORKSPACE_DIR / "worlds" / "maira_rg6_mount_world.vision_debug_case_d.sdf",
        model_variant="screwdriver_grasp",
        live_tool_entity="screwdriver_grasp",
        table_present=True,
        screwdriver_color_changed=False,
        gripper_intentionally_in_view=True,
        observation_target=(0.58, 0.00, 0.90),
        description="Default screwdriver with the robot moved closer so the wrist camera should include robot geometry.",
    ),
    VisionCase(
        name="case_e",
        sim_runner=WORKSPACE_DIR / "scripts" / "run_saved_maira_rg6_reference_project_vision_debug_case_e.sh",
        world=WORKSPACE_DIR / "worlds" / "maira_rg6_mount_world.vision_debug_case_e.sdf",
        model_variant="none",
        live_tool_entity=None,
        table_present=True,
        screwdriver_color_changed=False,
        gripper_intentionally_in_view=True,
        observation_target=(0.58, 0.00, 0.90),
        description="No screwdriver present, robot moved closer to test gripper false positives directly.",
    ),
]


def strftime_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def source_command(cmd: str) -> str:
    return (
        f"source /opt/ros/jazzy/setup.bash && "
        f"source {WORKSPACE_DIR}/install/setup.bash && "
        f"export GZ_SIM_RESOURCE_PATH={WORKSPACE_DIR}/models:${{GZ_SIM_RESOURCE_PATH:-}} && "
        f"export IGN_GAZEBO_RESOURCE_PATH={WORKSPACE_DIR}/models:${{IGN_GAZEBO_RESOURCE_PATH:-}} && "
        f"{cmd}"
    )


def extract_float(line: str) -> float:
    return float(line.split(":", 1)[1].strip())


def capture_world_poses(topic: str = POSE_TOPIC, timeout_sec: float = 6.0) -> dict[str, dict[str, Any]]:
    cmd = ["bash", "-lc", source_command(f"timeout {int(timeout_sec)} gz topic -e -n 1 -t {topic}")]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    poses: dict[str, dict[str, Any]] = {}
    lines = result.stdout.splitlines()
    current_name: Optional[str] = None
    current_position: dict[str, float] = {}
    current_orientation: dict[str, float] = {}
    section: Optional[str] = None
    inside_pose = False
    for line in lines:
        stripped = line.strip()
        if stripped == "pose {":
            inside_pose = True
            current_name = None
            current_position = {}
            current_orientation = {}
            section = None
            continue
        if not inside_pose:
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
                inside_pose = False
            else:
                section = None
            continue
        if section == "position" and stripped.startswith(("x:", "y:", "z:")):
            current_position[stripped[0]] = extract_float(stripped)
            continue
        if section == "orientation" and stripped.startswith(("x:", "y:", "z:", "w:")):
            current_orientation[stripped[0]] = extract_float(stripped)
    return poses


def sample_tool_pose(tool_name: Optional[str]) -> Optional[dict[str, Any]]:
    if not tool_name:
        return None
    poses = capture_world_poses()
    return poses.get(tool_name)


def ensure_generated_urdf() -> None:
    GENERATED_URDF.parent.mkdir(parents=True, exist_ok=True)
    doc = xacro.process_file(str(CANONICAL_XACRO))
    GENERATED_URDF.write_text(doc.toxml(), encoding="utf-8")


def start_process(command: str, log_path: Path) -> subprocess.Popen[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(
        ["bash", "-lc", command],
        cwd=str(WORKSPACE_DIR),
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        preexec_fn=os.setsid,
    )


def stop_process(process: Optional[subprocess.Popen[str]]) -> None:
    if process is None or process.poll() is not None:
        return
    pgid = os.getpgid(process.pid)
    os.killpg(pgid, signal.SIGTERM)
    try:
        process.wait(timeout=8.0)
    except subprocess.TimeoutExpired:
        os.killpg(pgid, signal.SIGKILL)
        process.wait(timeout=4.0)


def cleanup_runtime_processes() -> None:
    patterns = [
        "gz sim",
        "ros2 launch /home/zaryab_khan/maira_ws/src/maira7m_custom/launch/maira_rg6_reference_project.vision_debug_case_",
        "ros2 launch /home/zaryab_khan/maira_ws/src/maira_tool_handover/launch/vision_debug_suite.launch.py",
        "robot_state_publisher.*maira_rg6_reference_project.vision_debug_case_",
        "ros_gz_bridge.*maira7M_camera",
        "ros_gz_bridge.*overview_camera",
        "ros2 run controller_manager spawner",
        "tool_selector",
        "yolo_detector",
    ]
    for pattern in patterns:
        subprocess.run(["bash", "-lc", f"pkill -f '{pattern}' >/dev/null 2>&1 || true"], check=False)


class VisionDebugNode(Node):
    def __init__(self, output_root: Path) -> None:
        super().__init__("vision_model_debug_suite")
        self.output_root = output_root
        self.bridge = CvBridge()
        self.latest_joint_state: Optional[JointState] = None
        self.latest_images: dict[str, Image] = {}
        self.latest_detections: Optional[Detection2DArray] = None
        self.detection_frames: deque[dict[str, Any]] = deque()

        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 20)
        self.create_subscription(Image, "/maira7M_camera/image_raw", self._image_cb("wrist_raw"), 10)
        self.create_subscription(Image, "/tool_debug_image", self._image_cb("tool_debug"), 10)
        self.create_subscription(Image, "/overview_camera/image_raw", self._image_cb("overview"), 10)
        self.create_subscription(Detection2DArray, "/tool_detections", self._detections_cb, 20)

        self.tool_request_pub = self.create_publisher(String, "/tool_request", 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray, "/rg6_reference_controller/commands", 10)
        self.arm_action = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")

    def reset_case_state(self) -> None:
        self.latest_joint_state = None
        self.latest_images = {}
        self.latest_detections = None
        self.detection_frames.clear()

    def _joint_state_cb(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def _image_cb(self, key: str):
        def callback(msg: Image) -> None:
            self.latest_images[key] = msg

        return callback

    def _detections_cb(self, msg: Detection2DArray) -> None:
        frame = {
            "time_wall": time.time(),
            "stamp_ros": {"sec": int(msg.header.stamp.sec), "nanosec": int(msg.header.stamp.nanosec)},
            "frame_id": msg.header.frame_id,
            "detections": [],
        }
        for detection in msg.detections:
            labels = []
            for result in detection.results:
                labels.append(
                    {
                        "label": result.hypothesis.class_id,
                        "score": float(result.hypothesis.score),
                    }
                )
            frame["detections"].append(
                {
                    "labels": labels,
                    "bbox": {
                        "center_x": float(detection.bbox.center.position.x),
                        "center_y": float(detection.bbox.center.position.y),
                        "size_x": float(detection.bbox.size_x),
                        "size_y": float(detection.bbox.size_y),
                    },
                }
            )
        self.latest_detections = msg
        self.detection_frames.append(frame)
        self._trim_detections()

    def _trim_detections(self) -> None:
        cutoff = time.time() - max(10.0, DETECTION_WINDOW_SEC * 3.0)
        while self.detection_frames and self.detection_frames[0]["time_wall"] < cutoff:
            self.detection_frames.popleft()

    def wait_for_streams(self, timeout_sec: float = STREAM_TIMEOUT_SEC) -> None:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
            if (
                self.latest_joint_state is not None
                and "wrist_raw" in self.latest_images
                and "tool_debug" in self.latest_images
                and "overview" in self.latest_images
                and self.arm_action.wait_for_server(timeout_sec=0.2)
            ):
                return
        raise RuntimeError("Timed out waiting for joint states, images, or arm controller action server.")

    def spin_for(self, duration_sec: float) -> None:
        deadline = time.time() + duration_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)

    def current_joint_positions(self) -> np.ndarray:
        if self.latest_joint_state is None:
            raise RuntimeError("No joint state available.")
        joint_map = dict(zip(self.latest_joint_state.name, self.latest_joint_state.position))
        return np.array([joint_map.get(joint, 0.0) for joint in ARM_JOINTS], dtype=float)

    def publish_tool_request(self, label: str) -> None:
        msg = String(data=label)
        for _ in range(TOOL_REQUEST_REPEATS):
            self.tool_request_pub.publish(msg)
            self.spin_for(0.15)

    def publish_gripper(self, value: float) -> None:
        msg = Float64MultiArray(data=[value])
        for _ in range(4):
            self.gripper_pub.publish(msg)
            self.spin_for(0.1)

    def execute_joint_goal(self, target_joints: np.ndarray, duration_sec: float) -> dict[str, Any]:
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        point = JointTrajectoryPoint()
        point.positions = target_joints.tolist()
        sec = int(duration_sec)
        point.time_from_start.sec = sec
        point.time_from_start.nanosec = int(round((duration_sec - sec) * 1_000_000_000))
        goal.trajectory.points = [point]

        send_future = self.arm_action.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future, timeout_sec=45.0)
        goal_handle = send_future.result()
        if goal_handle is None:
            return {"accepted": False, "status": None, "error_string": "send_goal_timeout"}
        if not goal_handle.accepted:
            return {"accepted": False, "status": None, "error_string": "goal_rejected"}

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=90.0)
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
            current = self.current_joint_positions()
            if float(np.max(np.abs(current - target_joints))) <= tolerance:
                return True
        return False

    def save_images(self, case_dir: Path) -> dict[str, str]:
        saved: dict[str, str] = {}
        for key, msg in self.latest_images.items():
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            path = case_dir / f"{key}.png"
            if not cv2.imwrite(str(path), image):
                raise RuntimeError(f"Failed to save image to {path}")
            saved[key] = str(path)
        return saved

    def detections_in_window(self, window_sec: float = DETECTION_WINDOW_SEC) -> list[dict[str, Any]]:
        cutoff = time.time() - window_sec
        return [frame for frame in self.detection_frames if frame["time_wall"] >= cutoff]


def build_case_summary(case: VisionCase, images: dict[str, str], detections_window: list[dict[str, Any]], live_tool_pose: Optional[dict[str, Any]], move_result: dict[str, Any], observation_solution: dict[str, Any], observation_ok: bool, observation_reasons: list[str]) -> dict[str, Any]:
    flattened: list[dict[str, Any]] = []
    for frame in detections_window:
        for detection in frame["detections"]:
            best_label = ""
            best_score = -1.0
            for label_result in detection["labels"]:
                if float(label_result["score"]) > best_score:
                    best_score = float(label_result["score"])
                    best_label = str(label_result["label"])
            flattened.append(
                {
                    "label": best_label,
                    "score": best_score,
                    "bbox": detection["bbox"],
                    "frame_id": frame["frame_id"],
                    "stamp_ros": frame["stamp_ros"],
                }
            )

    screwdriver_detections = [entry for entry in flattened if entry["label"].strip().lower() == "screwdriver"]
    any_detection = bool(flattened)
    highest = max(flattened, key=lambda entry: entry["score"], default=None)
    highest_screwdriver = max(screwdriver_detections, key=lambda entry: entry["score"], default=None)

    domain_notes = []
    if not any_detection:
        domain_notes.append("no_detections_published")
    elif not screwdriver_detections:
        domain_notes.append("detector_published_only_non_screwdriver_labels")
    if case.screwdriver_color_changed and not screwdriver_detections:
        domain_notes.append("bright_color_did_not_restore_detection")
    if case.gripper_intentionally_in_view and any(entry["label"].strip().lower() == "screwdriver" for entry in flattened):
        domain_notes.append("robot_in_view_and_screwdriver_predictions_present")
    if case.live_tool_entity is None and any(entry["label"].strip().lower() == "screwdriver" for entry in flattened):
        domain_notes.append("robot_only_scene_still_predicted_screwdriver")

    return {
        "case_name": case.name,
        "timestamp_utc": strftime_utc(),
        "description": case.description,
        "world_used": str(case.world),
        "sim_runner": str(case.sim_runner),
        "model_variant_used": case.model_variant,
        "table_present": case.table_present,
        "screwdriver_color_changed": case.screwdriver_color_changed,
        "gripper_intentionally_in_view": case.gripper_intentionally_in_view,
        "observation_target": list(case.observation_target),
        "observation_move": move_result,
        "observation_ik": {
            "reachable": observation_ok,
            "reasons": observation_reasons,
            "target_position": list(case.observation_target),
            "joints": [round(float(v), 6) for v in observation_solution["joints"]],
            "pos_error": round(float(observation_solution["pos_error"]), 6),
            "x_align": round(float(observation_solution["x_align"]), 6),
            "z_align": round(float(observation_solution["z_align"]), 6),
        },
        "images": images,
        "live_screwdriver_pose": live_tool_pose,
        "detections_window_sec": DETECTION_WINDOW_SEC,
        "detections_frame_count": len(detections_window),
        "detections": flattened,
        "detected_labels_and_confidences": [{"label": entry["label"], "score": entry["score"]} for entry in flattened],
        "any_detection_occurred": any_detection,
        "screwdriver_detected": bool(screwdriver_detections),
        "highest_confidence_detection": highest,
        "highest_confidence_screwdriver_detection": highest_screwdriver,
        "robot_or_gripper_false_positive": bool(case.live_tool_entity is None and screwdriver_detections),
        "robot_or_gripper_false_positive_assessment": (
            "true_from_robot_only_control"
            if case.live_tool_entity is None and screwdriver_detections
            else ("not_triggered_in_robot_only_control" if case.live_tool_entity is None else "not_auto_verified_here")
        ),
        "suggested_failure_factors": domain_notes,
    }


def write_case_summary_text(case_dir: Path, summary: dict[str, Any]) -> None:
    highest = summary.get("highest_confidence_detection")
    highest_text = "none"
    if highest:
        highest_text = f"{highest['label']} {highest['score']:.3f}"
    lines = [
        f"case_name={summary['case_name']}",
        f"description={summary['description']}",
        f"world_used={summary['world_used']}",
        f"model_variant_used={summary['model_variant_used']}",
        f"table_present={summary['table_present']}",
        f"screwdriver_color_changed={summary['screwdriver_color_changed']}",
        f"gripper_intentionally_in_view={summary['gripper_intentionally_in_view']}",
        f"observation_reachable={summary['observation_ik']['reachable']}",
        f"observation_move_succeeded={summary['observation_move'].get('succeeded')}",
        f"screwdriver_detected={summary['screwdriver_detected']}",
        f"highest_confidence_detection={highest_text}",
        f"robot_or_gripper_false_positive={summary['robot_or_gripper_false_positive_assessment']}",
        f"suggested_failure_factors={','.join(summary['suggested_failure_factors'])}",
    ]
    if summary["live_screwdriver_pose"] is not None:
        lines.append(f"live_screwdriver_pose={json.dumps(summary['live_screwdriver_pose'])}")
    (case_dir / "case_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_overall_summary(case_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    summary_by_case = {entry["case_name"]: entry for entry in case_summaries}
    case_a = summary_by_case.get("case_a")
    case_b = summary_by_case.get("case_b")
    case_c = summary_by_case.get("case_c")
    case_d = summary_by_case.get("case_d")
    case_e = summary_by_case.get("case_e")

    color_help = "inconclusive"
    if case_b and case_c:
        if case_b["screwdriver_detected"] and not case_c["screwdriver_detected"]:
            color_help = "yes"
        elif case_b["screwdriver_detected"] == case_c["screwdriver_detected"]:
            color_help = "no_clear_improvement"

    table_hurts = "inconclusive"
    if case_a and case_b:
        if case_a["screwdriver_detected"] and not case_b["screwdriver_detected"]:
            table_hurts = "yes"
        elif case_a["screwdriver_detected"] == case_b["screwdriver_detected"]:
            table_hurts = "no_clear_change"

    gripper_false_positive = "inconclusive"
    if case_e:
        gripper_false_positive = "yes" if case_e["robot_or_gripper_false_positive"] else "no_from_robot_only_control"

    sim_domain_failure = "inconclusive"
    screwdriver_cases = [entry for entry in case_summaries if entry["model_variant_used"] != "none"]
    if screwdriver_cases and all(not entry["screwdriver_detected"] for entry in screwdriver_cases):
        sim_domain_failure = "likely"
    elif screwdriver_cases and any(entry["screwdriver_detected"] for entry in screwdriver_cases):
        sim_domain_failure = "partial"

    return {
        "timestamp_utc": strftime_utc(),
        "output_root": str(OUTPUT_ROOT),
        "cases": case_summaries,
        "diagnosis": {
            "can_detect_single_screwdriver_in_sim": any(entry["screwdriver_detected"] for entry in screwdriver_cases),
            "does_color_help": color_help,
            "does_table_background_hurt": table_hurts,
            "does_gripper_create_false_positives": gripper_false_positive,
            "is_model_failing_on_sim_appearance": sim_domain_failure,
            "next_step": (
                "dataset_and_model_work"
                if sim_domain_failure in {"likely", "partial"}
                else "more_controlled_observation_checks"
            ),
        },
    }


def write_overall_summary_text(overall: dict[str, Any]) -> None:
    diagnosis = overall["diagnosis"]
    lines = [
        "Vision Model Debug Suite Summary",
        f"can_detect_single_screwdriver_in_sim={diagnosis['can_detect_single_screwdriver_in_sim']}",
        f"does_color_help={diagnosis['does_color_help']}",
        f"does_table_background_hurt={diagnosis['does_table_background_hurt']}",
        f"does_gripper_create_false_positives={diagnosis['does_gripper_create_false_positives']}",
        f"is_model_failing_on_sim_appearance={diagnosis['is_model_failing_on_sim_appearance']}",
        f"next_step={diagnosis['next_step']}",
    ]
    for case in overall["cases"]:
        highest = case.get("highest_confidence_detection")
        highest_text = "none" if highest is None else f"{highest['label']} {highest['score']:.3f}"
        lines.append(
            f"{case['case_name']}: screwdriver_detected={case['screwdriver_detected']} "
            f"highest_confidence_detection={highest_text} "
            f"failure_factors={','.join(case['suggested_failure_factors'])}"
        )
    (OUTPUT_ROOT / "overall_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_case(node: VisionDebugNode, kinematics: ArmKinematics, case: VisionCase) -> dict[str, Any]:
    case_dir = OUTPUT_ROOT / case.name
    case_dir.mkdir(parents=True, exist_ok=True)
    sim_log = case_dir / "sim.log"
    perception_log = case_dir / "perception.log"

    cleanup_runtime_processes()
    sim_proc = None
    perception_proc = None
    summary: dict[str, Any]

    try:
        node.reset_case_state()
        sim_proc = start_process(str(case.sim_runner), sim_log)
        time.sleep(SIM_STARTUP_SEC)
        if sim_proc.poll() is not None:
            raise RuntimeError(f"Simulation launcher exited early with code {sim_proc.returncode}.")

        perception_proc = start_process(
            source_command(f"ros2 launch {WORKSPACE_DIR}/src/maira_tool_handover/launch/vision_debug_suite.launch.py"),
            perception_log,
        )
        time.sleep(4.0)
        if perception_proc.poll() is not None:
            raise RuntimeError(f"Perception launcher exited early with code {perception_proc.returncode}.")

        node.wait_for_streams()
        node.publish_gripper(OPEN_VALUE)
        node.spin_for(0.8)

        observation_solution = kinematics.solve_pose(
            np.array(case.observation_target, dtype=float),
            np.array([1.0, 0.0, 0.0], dtype=float),
            TOPDOWN_Z_AXIS,
            node.current_joint_positions(),
        )
        observation_ok, observation_reasons = classify_pose_solution(
            observation_solution,
            np.array(case.observation_target, dtype=float),
        )
        move_action = node.execute_joint_goal(observation_solution["joints"], MOVE_DURATION_SEC)
        move_reached = False
        if move_action.get("succeeded"):
            move_reached = node.wait_until_close(observation_solution["joints"])
        node.spin_for(MOVE_SETTLE_SEC)

        node.publish_tool_request("screwdriver")
        node.spin_for(DETECTION_WINDOW_SEC)

        images = node.save_images(case_dir)
        detections_window = node.detections_in_window()
        live_tool_pose = sample_tool_pose(case.live_tool_entity)
        move_result = {
            "action": move_action,
            "succeeded": bool(move_action.get("succeeded")) and move_reached,
            "joint_reached": move_reached,
        }
        summary = build_case_summary(
            case,
            images,
            detections_window,
            live_tool_pose,
            move_result,
            observation_solution,
            observation_ok,
            observation_reasons,
        )
    except Exception as exc:
        error_summary = {
            "case_name": case.name,
            "timestamp_utc": strftime_utc(),
            "description": case.description,
            "world_used": str(case.world),
            "sim_runner": str(case.sim_runner),
            "model_variant_used": case.model_variant,
            "table_present": case.table_present,
            "screwdriver_color_changed": case.screwdriver_color_changed,
            "gripper_intentionally_in_view": case.gripper_intentionally_in_view,
            "observation_target": list(case.observation_target),
            "observation_move": {"action": None, "succeeded": False, "joint_reached": False},
            "observation_ik": {
                "reachable": False,
                "reasons": ["case_failed_before_measurement"],
                "target_position": list(case.observation_target),
                "joints": [],
                "pos_error": None,
                "x_align": None,
                "z_align": None,
            },
            "failure": str(exc),
            "images": {},
            "detections": [],
            "detected_labels_and_confidences": [],
            "any_detection_occurred": False,
            "screwdriver_detected": False,
            "highest_confidence_detection": None,
            "highest_confidence_screwdriver_detection": None,
            "robot_or_gripper_false_positive": False,
            "robot_or_gripper_false_positive_assessment": "not_run",
            "suggested_failure_factors": ["case_failed_before_measurement"],
            "live_screwdriver_pose": None,
        }
        try:
            error_summary["images"] = node.save_images(case_dir)
        except Exception:
            pass
        summary = error_summary
    finally:
        stop_process(perception_proc)
        stop_process(sim_proc)
        cleanup_runtime_processes()
        time.sleep(2.0)

    json_dump(case_dir / "detections.json", summary.get("detections", []))
    json_dump(case_dir / "case_summary.json", summary)
    write_case_summary_text(case_dir, summary)
    return summary


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    commands_used = [
        str(case.sim_runner) for case in CASES
    ] + [
        f"ros2 launch {WORKSPACE_DIR}/src/maira_tool_handover/launch/vision_debug_suite.launch.py",
        f"{WORKSPACE_DIR}/scripts/vision_model_debug_suite.py",
        "gz topic -e -n 1 -t /world/empty/pose/info",
    ]
    json_dump(OUTPUT_ROOT / "commands_used.json", commands_used)

    ensure_generated_urdf()
    kinematics = ArmKinematics(GENERATED_URDF)
    rclpy.init()
    node = VisionDebugNode(OUTPUT_ROOT)
    case_summaries: list[dict[str, Any]] = []
    try:
        for case in CASES:
            case_summaries.append(run_case(node, kinematics, case))
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    overall = build_overall_summary(case_summaries)
    json_dump(OUTPUT_ROOT / "overall_summary.json", overall)
    write_overall_summary_text(overall)
    return 0


if __name__ == "__main__":
    sys.exit(main())
