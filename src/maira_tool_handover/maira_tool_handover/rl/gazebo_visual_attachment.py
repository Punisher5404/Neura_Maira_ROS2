from __future__ import annotations

import json
import math
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import rclpy
from geometry_msgs.msg import Pose
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from tf2_ros import Buffer

from maira_tool_handover.rl.gazebo_episode_runner import _overlay_setup_shell, _sanitized_subprocess_env


@dataclass
class VisualAttachmentEvent:
    event: str
    tool_name: str
    timestamp_monotonic: float
    success: bool
    details: dict[str, Any]


def quat_multiply(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_inverse(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x, y, z, w = q
    norm = x * x + y * y + z * z + w * w
    if norm <= 1.0e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (-x / norm, -y / norm, -z / norm, w / norm)


def quat_rotate(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    vx, vy, vz, _ = quat_multiply(quat_multiply(q, (v[0], v[1], v[2], 0.0)), quat_inverse(q))
    return (vx, vy, vz)


def normalize_quat(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    norm = math.sqrt(sum(value * value for value in q))
    if norm <= 1.0e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return tuple(value / norm for value in q)  # type: ignore[return-value]


def pose_from_xyz_quat(xyz: tuple[float, float, float], quat_xyzw: tuple[float, float, float, float]) -> Pose:
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = [float(value) for value in xyz]
    qx, qy, qz, qw = normalize_quat(tuple(float(value) for value in quat_xyzw))
    pose.orientation.x = qx
    pose.orientation.y = qy
    pose.orientation.z = qz
    pose.orientation.w = qw
    return pose


def pose_to_xyz_quat(pose: Pose) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    return (
        (float(pose.position.x), float(pose.position.y), float(pose.position.z)),
        normalize_quat(
            (
                float(pose.orientation.x),
                float(pose.orientation.y),
                float(pose.orientation.z),
                float(pose.orientation.w),
            )
        ),
    )


class GazeboVisualAttachment:
    def __init__(
        self,
        node,
        tf_buffer: Buffer,
        world_name: str = "empty",
        target_frame: str = "world",
        grasp_link: str = "rg6_grasp_frame",
        follow_rate_hz: float = 30.0,
    ):
        self.node = node
        self.tf_buffer = tf_buffer
        self.world_name = world_name
        self.target_frame = target_frame
        self.grasp_link = grasp_link
        self.follow_period = 1.0 / max(1.0, float(follow_rate_hz))
        self.client = node.create_client(SetEntityPose, f"/world/{world_name}/set_pose")
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.attached_tool: str | None = None
        self.tool_in_gripper_xyz = (0.0, 0.0, 0.0)
        self.tool_in_gripper_quat = (0.0, 0.0, 0.0, 1.0)
        self.last_pose: Pose | None = None

    def _now(self) -> float:
        return float(time.monotonic())

    def _event(self, event: str, tool_name: str, success: bool, **details) -> VisualAttachmentEvent:
        payload = VisualAttachmentEvent(
            event=event,
            tool_name=tool_name,
            timestamp_monotonic=self._now(),
            success=bool(success),
            details=details,
        )
        self.node.get_logger().info("SIM_TO_REAL_VISUAL_ATTACHMENT_EVENT " + json.dumps(asdict(payload), sort_keys=True))
        return payload

    def _run_shell(self, command: str, timeout_sec: float = 8.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", "-lc", f"{_overlay_setup_shell()} && {command}"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
            env=_sanitized_subprocess_env(),
        )

    def _lookup_gripper_pose(self) -> Pose | None:
        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame,
                self.grasp_link,
                rclpy_time_zero(),
                timeout=rclpy_duration(seconds=1.0),
            )
        except Exception as exc:
            self.node.get_logger().warning(f"Visual attachment TF lookup failed: {exc}")
            return None
        pose = Pose()
        pose.position.x = transform.transform.translation.x
        pose.position.y = transform.transform.translation.y
        pose.position.z = transform.transform.translation.z
        pose.orientation = transform.transform.rotation
        return pose

    def _parse_pose_info(self, text: str, entity_name: str) -> Pose | None:
        pose_pattern = re.compile(r"pose\s*\{(.*?)\n\}", re.S)
        for block in pose_pattern.findall(text):
            name_match = re.search(r'name:\s*"([^"]+)"', block)
            if not name_match or name_match.group(1).strip() != entity_name:
                continue
            return pose_from_xyz_quat(
                (
                    self._extract_scalar(block, "position", "x"),
                    self._extract_scalar(block, "position", "y"),
                    self._extract_scalar(block, "position", "z"),
                ),
                (
                    self._extract_scalar(block, "orientation", "x"),
                    self._extract_scalar(block, "orientation", "y"),
                    self._extract_scalar(block, "orientation", "z"),
                    self._extract_scalar(block, "orientation", "w", 1.0),
                ),
            )
        return None

    @staticmethod
    def _extract_scalar(block: str, section: str, axis: str, default: float = 0.0) -> float:
        section_match = re.search(rf"{section}\s*\{{(.*?)\}}", block, re.S)
        if not section_match:
            return default
        value_match = re.search(rf"{axis}:\s*([-+0-9.eE]+)", section_match.group(1))
        if not value_match:
            return default
        return float(value_match.group(1))

    def query_tool_pose(self, tool_name: str) -> Pose | None:
        completed = self._run_shell(f"gz topic -e -n 1 -t /world/{self.world_name}/pose/info", timeout_sec=8.0)
        if completed.returncode != 0 or not completed.stdout.strip():
            self.node.get_logger().warning(
                f"Visual attachment pose query failed for {tool_name}: {completed.stderr[-500:]}"
            )
            return None
        return self._parse_pose_info(completed.stdout, tool_name)

    def _set_model_pose(self, tool_name: str, pose: Pose, wait: bool = False) -> bool:
        if not self.client.service_is_ready() and not self.client.wait_for_service(timeout_sec=1.0):
            self.node.get_logger().warning(f"Gazebo SetEntityPose service is not ready for {tool_name}")
            return False
        request = SetEntityPose.Request()
        request.entity = Entity(name=tool_name, type=Entity.MODEL)
        request.pose = pose
        future = self.client.call_async(request)
        if not wait:
            return True
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=2.0)
        return bool(future.done() and future.result() and future.result().success)

    def attach(self, tool_name: str) -> VisualAttachmentEvent:
        gripper_pose = self._lookup_gripper_pose()
        tool_pose = self.query_tool_pose(tool_name)
        if gripper_pose is None or tool_pose is None:
            return self._event("attach", tool_name, False, reason="missing_pose")
        gripper_xyz, gripper_quat = pose_to_xyz_quat(gripper_pose)
        tool_xyz, tool_quat = pose_to_xyz_quat(tool_pose)
        inv_gripper_quat = quat_inverse(gripper_quat)
        delta_world = (
            tool_xyz[0] - gripper_xyz[0],
            tool_xyz[1] - gripper_xyz[1],
            tool_xyz[2] - gripper_xyz[2],
        )
        with self._lock:
            self.tool_in_gripper_xyz = quat_rotate(inv_gripper_quat, delta_world)
            self.tool_in_gripper_quat = normalize_quat(quat_multiply(inv_gripper_quat, tool_quat))
            self.attached_tool = tool_name
            self.last_pose = tool_pose
        self.start_following()
        return self._event(
            "attach",
            tool_name,
            True,
            tool_in_gripper_xyz=list(self.tool_in_gripper_xyz),
            tool_in_gripper_quat=list(self.tool_in_gripper_quat),
        )

    def detach(self, tool_name: str, final_position: tuple[float, float, float] | None = None) -> VisualAttachmentEvent:
        with self._lock:
            last_pose = self.last_pose
            current_tool = self.attached_tool
            self.attached_tool = None
        if current_tool and current_tool != tool_name:
            self.node.get_logger().warning(f"Detaching {tool_name}, but active attachment was {current_tool}")
        final_pose = last_pose or self.query_tool_pose(tool_name)
        if final_pose is not None and final_position is not None:
            final_pose.position.x = float(final_position[0])
            final_pose.position.y = float(final_position[1])
            final_pose.position.z = float(final_position[2])
        success = bool(final_pose is not None and self._set_model_pose(tool_name, final_pose, wait=True))
        return self._event(
            "detach",
            tool_name,
            success,
            final_position=list(final_position) if final_position is not None else None,
        )

    def start_following(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._follow_loop, name="gazebo_visual_attachment_follow", daemon=True)
        self._thread.start()

    def stop_following(self):
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def _follow_loop(self):
        while not self._stop_event.is_set():
            with self._lock:
                tool_name = self.attached_tool
                offset_xyz = self.tool_in_gripper_xyz
                offset_quat = self.tool_in_gripper_quat
            if not tool_name:
                time.sleep(self.follow_period)
                continue
            gripper_pose = self._lookup_gripper_pose()
            if gripper_pose is None:
                time.sleep(self.follow_period)
                continue
            gripper_xyz, gripper_quat = pose_to_xyz_quat(gripper_pose)
            offset_world = quat_rotate(gripper_quat, offset_xyz)
            tool_xyz = (
                gripper_xyz[0] + offset_world[0],
                gripper_xyz[1] + offset_world[1],
                gripper_xyz[2] + offset_world[2],
            )
            tool_quat = normalize_quat(quat_multiply(gripper_quat, offset_quat))
            pose = pose_from_xyz_quat(tool_xyz, tool_quat)
            self._set_model_pose(tool_name, pose, wait=False)
            with self._lock:
                if self.attached_tool == tool_name:
                    self.last_pose = pose
            time.sleep(self.follow_period)


def rclpy_time_zero():
    from rclpy.time import Time

    return Time()


def rclpy_duration(seconds: float):
    from rclpy.duration import Duration

    return Duration(seconds=seconds)
