#!/usr/bin/env python3
from __future__ import annotations

import math
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from scipy.optimize import minimize
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


OUTPUT_DIR = Path("/home/zaryab_khan/maira_ws/generated/grasp_backup_test")
ARM_TOPIC = "/arm_controller/joint_trajectory"
GRIPPER_TOPIC = "/rg6_reference_controller/commands"
WORLD_DYNAMIC_POSE_TOPIC = "/world/empty/dynamic_pose/info"
GENERATED_URDF = Path("/home/zaryab_khan/maira_ws/generated/maira_rg6_reference_project.grasp_backup_test.urdf")
TARGET_TOOL = "screwdriver_grasp"
ARM_JOINTS = [
    "maira7M_joint1",
    "maira7M_joint2",
    "maira7M_joint3",
    "maira7M_joint4",
    "maira7M_joint5",
    "maira7M_joint6",
    "maira7M_joint7",
]
OPEN_VALUE = 0.55
CLOSE_VALUE = 1.30
PREGRASP_HIGH_OFFSET = 0.10
PREGRASP_MID_OFFSET = 0.06
GRASP_OFFSET = 0.025
LIFT_OFFSET = 0.16
ARM_MOVE_SEC = 3.5
SETTLE_SEC = 1.5
SUCCESS_Z_DELTA = 0.04


def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class ArmKinematics:
    def __init__(self, urdf_path: Path) -> None:
        root = ET.parse(urdf_path).getroot()
        self.parent_to_joint = {}
        self.joints_by_name = {}
        for joint in root.findall("joint"):
            self.joints_by_name[joint.attrib["name"]] = joint
            child = joint.find("child")
            if child is not None:
                self.parent_to_joint[child.attrib["link"]] = joint

        self.arm_limits = []
        for joint_name in ARM_JOINTS:
            joint = self.joints_by_name[joint_name]
            limit = joint.find("limit")
            self.arm_limits.append((float(limit.attrib["lower"]), float(limit.attrib["upper"])))

        self.chain_to_grasp = self._chain_to("rg6_grasp_frame")

    def _chain_to(self, target_link: str) -> list[ET.Element]:
        chain = []
        link = target_link
        while link in self.parent_to_joint:
            joint = self.parent_to_joint[link]
            chain.append(joint)
            link = joint.find("parent").attrib["link"]
        return list(reversed(chain))

    @staticmethod
    def _rpy_to_rotation(rpy: np.ndarray) -> np.ndarray:
        roll, pitch, yaw = rpy
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        return np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )

    def _origin_transform(self, joint: ET.Element) -> np.ndarray:
        transform = np.eye(4)
        origin = joint.find("origin")
        if origin is None:
            return transform
        xyz = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")
        transform[:3, :3] = self._rpy_to_rotation(rpy)
        transform[:3, 3] = xyz
        return transform

    @staticmethod
    def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
        axis = np.array(axis, dtype=float)
        axis /= np.linalg.norm(axis)
        x, y, z = axis
        c = math.cos(angle)
        s = math.sin(angle)
        C = 1.0 - c
        rotation = np.array(
            [
                [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
            ]
        )
        transform = np.eye(4)
        transform[:3, :3] = rotation
        return transform

    def fk(self, arm_positions: np.ndarray) -> np.ndarray:
        transform = np.eye(4)
        for joint in self.chain_to_grasp:
            transform = transform @ self._origin_transform(joint)
            if joint.attrib.get("type") != "fixed":
                joint_name = joint.attrib["name"]
                if joint_name in ARM_JOINTS:
                    angle = arm_positions[ARM_JOINTS.index(joint_name)]
                elif joint_name.startswith("rg6_"):
                    angle = OPEN_VALUE
                else:
                    angle = 0.0
                axis = np.fromstring(joint.find("axis").attrib.get("xyz", "0 0 1"), sep=" ")
                transform = transform @ self._axis_rotation(axis, angle)
        return transform

    def solve(self, target_position: np.ndarray, desired_x_axis: np.ndarray, seed: np.ndarray) -> np.ndarray:
        desired_x_axis = desired_x_axis / np.linalg.norm(desired_x_axis)

        def cost(positions: np.ndarray) -> float:
            transform = self.fk(positions)
            position = transform[:3, 3]
            rotation = transform[:3, :3]
            x_axis = rotation[:, 0]
            z_axis = rotation[:, 2]
            pos_cost = 900.0 * np.sum((position - target_position) ** 2)
            x_cost = 25.0 * np.sum((x_axis - desired_x_axis) ** 2)
            z_cost = 40.0 * ((z_axis[0]) ** 2 + (z_axis[1]) ** 2 + (z_axis[2] + 1.0) ** 2)
            smooth_cost = 0.02 * np.sum((positions - seed) ** 2)
            return pos_cost + x_cost + z_cost + smooth_cost

        result = minimize(
            cost,
            seed,
            method="L-BFGS-B",
            bounds=self.arm_limits,
            options={"maxiter": 450},
        )
        if not result.success:
            raise RuntimeError(f"IK solve failed: {result.message}")
        return result.x


class GraspTestNode(Node):
    def __init__(self) -> None:
        super().__init__("grasp_screwdriver_backup_test")
        self.bridge = CvBridge()
        self.latest_images: Dict[str, Image] = {}
        self.latest_joint_state: Optional[JointState] = None
        self.create_subscription(Image, "/overview_camera/image_raw", self._image_cb("overview"), 10)
        self.create_subscription(Image, "/maira7M_camera/image_raw", self._image_cb("maira"), 10)
        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 20)
        self.arm_pub = self.create_publisher(JointTrajectory, ARM_TOPIC, 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray, GRIPPER_TOPIC, 10)

    def _image_cb(self, key: str):
        def cb(msg: Image) -> None:
            self.latest_images[key] = msg
        return cb

    def _joint_state_cb(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def wait_for_data(self, timeout: float = 15.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
            if "overview" in self.latest_images and "maira" in self.latest_images and self.latest_joint_state is not None:
                return
        raise RuntimeError("Timed out waiting for camera and joint state data.")

    def publish_arm(self, positions: list[float], duration_sec: float) -> None:
        msg = JointTrajectory()
        msg.joint_names = ARM_JOINTS
        point = JointTrajectoryPoint()
        point.positions = positions
        sec = int(duration_sec)
        nanosec = int(round((duration_sec - sec) * 1_000_000_000))
        point.time_from_start.sec = sec
        point.time_from_start.nanosec = nanosec
        msg.points = [point]
        self.arm_pub.publish(msg)

    def publish_gripper(self, value: float) -> None:
        self.gripper_pub.publish(Float64MultiArray(data=[value]))

    def save_images(self, stem: str) -> list[Path]:
        saved = []
        for key, msg in self.latest_images.items():
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            path = OUTPUT_DIR / f"{stem}_{key}.png"
            cv2.imwrite(str(path), image)
            saved.append(path)
        return saved

    def current_joint_positions(self) -> Dict[str, float]:
        if self.latest_joint_state is None:
            return {}
        return dict(zip(self.latest_joint_state.name, self.latest_joint_state.position))


def capture_tool_pose(tool_name: str) -> Optional[dict[str, float]]:
    cmd = [
        "bash",
        "-lc",
        f"timeout 5 gz topic -e -n 1 -t {WORLD_DYNAMIC_POSE_TOPIC} | sed -n '1,260p'",
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    lines = result.stdout.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == f'name: "{tool_name}"':
            data: dict[str, float] = {}
            current_section: Optional[str] = None
            pose_depth = 0
            for sub in lines[i + 1 : i + 24]:
                stripped = sub.strip()
                if stripped == "pose {":
                    break
                if stripped.startswith("position {"):
                    current_section = "position"
                    pose_depth += 1
                    continue
                if stripped.startswith("orientation {"):
                    current_section = "orientation"
                    pose_depth += 1
                    continue
                if stripped == "}":
                    if pose_depth > 0:
                        pose_depth -= 1
                    current_section = None
                    continue
                if stripped.startswith("x:"):
                    key = "qx" if current_section == "orientation" else "x"
                    data[key] = float(stripped.split(":", 1)[1])
                elif stripped.startswith("y:"):
                    key = "qy" if current_section == "orientation" else "y"
                    data[key] = float(stripped.split(":", 1)[1])
                elif stripped.startswith("z:"):
                    key = "qz" if current_section == "orientation" else "z"
                    data[key] = float(stripped.split(":", 1)[1])
                elif stripped.startswith("w:"):
                    data["qw"] = float(stripped.split(":", 1)[1])
            if {"x", "y", "z", "qx", "qy", "qz", "qw"} <= data.keys():
                return data
    return None


def write_summary(lines: list[str]) -> Path:
    summary_path = OUTPUT_DIR / "grasp_test_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not GENERATED_URDF.exists():
        raise FileNotFoundError(f"Missing generated URDF: {GENERATED_URDF}")

    kinematics = ArmKinematics(GENERATED_URDF)
    rclpy.init()
    node = GraspTestNode()

    try:
        node.wait_for_data()
        summary = [
            "Grasp Backup Test Summary",
            f"target_tool={TARGET_TOOL}",
            "arm_topic=/arm_controller/joint_trajectory",
            "gripper_topic=/rg6_reference_controller/commands",
            f"gripper_open_command={OPEN_VALUE:.2f}",
            f"gripper_close_command={CLOSE_VALUE:.2f}",
            "approach_style=live_pose_top_down_centered_collision",
        ]

        before_pose = capture_tool_pose(TARGET_TOOL)
        if before_pose is None:
            raise RuntimeError(f"Missing dynamic pose for {TARGET_TOOL}")
        summary.append(f"before_pose={before_pose}")
        saved = []
        saved.extend(node.save_images("before_grasp"))

        rotation = quaternion_to_matrix(before_pose["qx"], before_pose["qy"], before_pose["qz"], before_pose["qw"])
        tool_long_axis = rotation @ np.array([0.0, 1.0, 0.0])
        tool_long_axis[2] = 0.0
        if np.linalg.norm(tool_long_axis) < 1e-6:
            tool_long_axis = np.array([0.0, 1.0, 0.0])
        tool_long_axis /= np.linalg.norm(tool_long_axis)
        desired_x_axis = np.cross(tool_long_axis, np.array([0.0, 0.0, -1.0]))
        if np.linalg.norm(desired_x_axis) < 1e-6:
            desired_x_axis = np.array([1.0, 0.0, 0.0])
        desired_x_axis /= np.linalg.norm(desired_x_axis)
        if desired_x_axis[0] < 0.0:
            desired_x_axis *= -1.0

        tool_center = np.array([before_pose["x"], before_pose["y"], before_pose["z"]])
        summary.append(f"tool_center={tool_center.tolist()}")
        summary.append(f"tool_long_axis={tool_long_axis.tolist()}")
        summary.append(f"desired_gripper_x_axis={desired_x_axis.tolist()}")

        joint_positions = node.current_joint_positions()
        seed = np.array([joint_positions.get(joint_name, 0.0) for joint_name in ARM_JOINTS], dtype=float)
        target_positions = {
            "pregrasp_high": tool_center + np.array([0.0, 0.0, PREGRASP_HIGH_OFFSET]),
            "pregrasp_mid": tool_center + np.array([0.0, 0.0, PREGRASP_MID_OFFSET]),
            "grasp": tool_center + np.array([0.0, 0.0, GRASP_OFFSET]),
            "lift_mid": tool_center + np.array([0.0, 0.0, PREGRASP_MID_OFFSET]),
            "lift_high": tool_center + np.array([0.0, 0.0, LIFT_OFFSET]),
        }

        solved_arm_targets: dict[str, np.ndarray] = {}
        for stage_name in ("pregrasp_high", "pregrasp_mid", "grasp", "lift_mid", "lift_high"):
            seed = kinematics.solve(target_positions[stage_name], desired_x_axis, seed)
            solved_arm_targets[stage_name] = seed.copy()
            summary.append(f"{stage_name}_target={target_positions[stage_name].tolist()}")
            summary.append(f"{stage_name}_joints={[round(value, 6) for value in seed.tolist()]}")

        sequence = [
            ("pregrasp_high", solved_arm_targets["pregrasp_high"], OPEN_VALUE, ARM_MOVE_SEC, SETTLE_SEC),
            ("pregrasp_mid", solved_arm_targets["pregrasp_mid"], OPEN_VALUE, ARM_MOVE_SEC, SETTLE_SEC),
            ("grasp", solved_arm_targets["grasp"], OPEN_VALUE, ARM_MOVE_SEC, SETTLE_SEC),
            ("close", None, CLOSE_VALUE, 2.0, 1.5),
            ("lift_mid", solved_arm_targets["lift_mid"], CLOSE_VALUE, ARM_MOVE_SEC, SETTLE_SEC),
            ("lift_high", solved_arm_targets["lift_high"], CLOSE_VALUE, ARM_MOVE_SEC, 2.0),
        ]

        node.publish_gripper(OPEN_VALUE)
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.1)
        time.sleep(1.0)

        for stage_name, arm_positions, gripper_value, move_sec, settle_sec in sequence:
            node.publish_gripper(gripper_value)
            if arm_positions is not None:
                node.publish_arm(arm_positions.tolist(), move_sec)
            deadline = time.time() + move_sec + settle_sec
            while time.time() < deadline:
                rclpy.spin_once(node, timeout_sec=0.2)
            saved.extend(node.save_images(stage_name))
            pose = capture_tool_pose(TARGET_TOOL)
            summary.append(f"{stage_name}_pose={pose}")
            joints = node.current_joint_positions()
            if "rg6_joint" in joints:
                summary.append(f"{stage_name}_rg6_joint={joints['rg6_joint']:.6f}")

        after_pose = capture_tool_pose(TARGET_TOOL)
        summary.append(f"after_pose={after_pose}")

        lifted = False
        if before_pose and after_pose:
            lifted = after_pose["z"] > before_pose["z"] + SUCCESS_Z_DELTA
        summary.append(f"tool_lifted={lifted}")
        summary.append("saved_images=" + ",".join(str(path) for path in saved))
        summary_path = write_summary(summary)
        print(summary_path)
        print(f"tool_lifted={lifted}")
        return 0 if lifted else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
