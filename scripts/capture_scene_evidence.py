#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


OUTPUT_DIR = Path("/home/zaryab_khan/maira_ws/generated/grasp_backup_test")
WORLD_DYNAMIC_POSE_TOPIC = "/world/empty/dynamic_pose/info"
TABLE_TOP_Z = 0.75
TOOLS = {
    "screwdriver_grasp": {"collision_pose": [0.0, 0.0, 0.0], "size": [0.03, 0.165, 0.03]},
    "spanner": {"collision_pose": [-0.070655265, -0.002525, -0.01616], "size": [0.139899584, 0.005, 0.032]},
    "saw": {"collision_pose": [-0.275971313, -0.078463081, -0.013], "size": [0.551886598, 0.156926163, 0.026]},
    "hammer": {"collision_pose": [-0.150249283, -0.080785858, -0.02], "size": [0.300498566, 0.161571716, 0.04]},
}


def capture_dynamic_poses() -> Dict[str, Dict[str, float]]:
    cmd = [
        "bash",
        "-lc",
        f"timeout 5 gz topic -e -n 1 -t {WORLD_DYNAMIC_POSE_TOPIC}",
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    lines = result.stdout.splitlines()
    poses: Dict[str, Dict[str, float]] = {}
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith('name: "'):
            continue
        name = stripped.split('"', 2)[1]
        if name not in TOOLS:
            continue
        data: Dict[str, float] = {}
        section = None
        for sub in lines[index + 1 : index + 24]:
            entry = sub.strip()
            if entry == "position {":
                section = "position"
                continue
            if entry == "orientation {":
                section = "orientation"
                continue
            if entry == "}":
                section = None
                continue
            if entry.startswith("x:"):
                data["x" if section == "position" else "qx"] = float(entry.split(":", 1)[1])
            elif entry.startswith("y:"):
                data["y" if section == "position" else "qy"] = float(entry.split(":", 1)[1])
            elif entry.startswith("z:"):
                data["z" if section == "position" else "qz"] = float(entry.split(":", 1)[1])
            elif entry.startswith("w:"):
                data["qw"] = float(entry.split(":", 1)[1])
        if {"x", "y", "z", "qx", "qy", "qz", "qw"} <= data.keys():
            poses[name] = data
    return poses


def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ]
    )


def collision_bottom_world_z(pose: Dict[str, float], collision_pose: list[float], size: list[float]) -> float:
    rotation = quaternion_to_matrix(pose["qx"], pose["qy"], pose["qz"], pose["qw"])
    center = np.array([pose["x"], pose["y"], pose["z"]]) + rotation @ np.array(collision_pose)
    hx, hy, hz = (dim / 2.0 for dim in size)
    min_z = math.inf
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            for sz in (-hz, hz):
                world_corner = center + rotation @ np.array([sx, sy, sz])
                min_z = min(min_z, float(world_corner[2]))
    return min_z


class SceneCaptureNode(Node):
    def __init__(self) -> None:
        super().__init__("scene_capture_evidence")
        self.bridge = CvBridge()
        self.images: Dict[str, Image] = {}
        self.create_subscription(Image, "/overview_camera/image_raw", self._image_cb("overview"), 10)
        self.create_subscription(Image, "/maira7M_camera/image_raw", self._image_cb("maira"), 10)

    def _image_cb(self, key: str):
        def cb(msg: Image) -> None:
            self.images[key] = msg

        return cb

    def wait_for_images(self, timeout_sec: float = 20.0) -> None:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
            if "overview" in self.images and "maira" in self.images:
                return
        raise RuntimeError("Timed out waiting for overview and MAiRA images.")

    def write_images(self) -> Dict[str, Path]:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        saved: Dict[str, Path] = {}
        overview = self.bridge.imgmsg_to_cv2(self.images["overview"], desired_encoding="bgr8")
        maira = self.bridge.imgmsg_to_cv2(self.images["maira"], desired_encoding="bgr8")

        overview_path = OUTPUT_DIR / "postfix_overview.png"
        close_path = OUTPUT_DIR / "postfix_overview_close.png"
        maira_path = OUTPUT_DIR / "postfix_maira.png"

        cv2.imwrite(str(overview_path), overview)
        h, w = overview.shape[:2]
        crop = overview[int(h * 0.05) : int(h * 0.7), int(w * 0.2) : int(w * 0.8)]
        cv2.imwrite(str(close_path), crop)
        cv2.imwrite(str(maira_path), maira)

        saved["overview"] = overview_path
        saved["overview_close"] = close_path
        saved["maira"] = maira_path
        return saved


def main() -> int:
    rclpy.init()
    node = SceneCaptureNode()
    try:
        node.wait_for_images()
        saved = node.write_images()
        time.sleep(1.0)
        poses = capture_dynamic_poses()
    finally:
        node.destroy_node()
        rclpy.shutdown()

    lines = [
        "Grasp Backup Scene Contact Verification",
        f"table_top_z={TABLE_TOP_Z:.6f}",
        f"saved_images={json.dumps({key: str(value) for key, value in saved.items()}, indent=2)}",
    ]

    all_resting = True
    for name, spec in TOOLS.items():
        pose = poses.get(name)
        if pose is None:
            lines.append(f"{name}=missing_dynamic_pose")
            all_resting = False
            continue
        collision_bottom = collision_bottom_world_z(pose, spec["collision_pose"], spec["size"])
        clearance = collision_bottom - TABLE_TOP_Z
        resting = collision_bottom >= TABLE_TOP_Z - 0.004
        all_resting = all_resting and resting
        lines.append(
            f"{name}: model_z={pose['z']:.6f}, collision_bottom_z={collision_bottom:.6f}, clearance_vs_table={clearance:.6f}, resting_ok={resting}"
        )

    lines.append(f"all_tools_resting_ok={all_resting}")
    summary_path = OUTPUT_DIR / "tool_contact_fix_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary_path)
    return 0 if all_resting else 1


if __name__ == "__main__":
    raise SystemExit(main())
