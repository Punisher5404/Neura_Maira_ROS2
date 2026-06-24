from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import dataclass
from typing import Any

from maira_tool_handover.rl.evaluate_gazebo_motion_metrics import find_latest_metric_log, parse_log
from maira_tool_handover.rl.gazebo_gripper_bridge import GazeboGripperBridge
from maira_tool_handover.rl.gazebo_episode_runner import WORKSPACE_ROOT, _overlay_setup_shell, _sanitized_subprocess_env
from maira_tool_handover.rl.gazebo_tool_scene_manager import TOOL_CLASS_CONFIG


PLACE_POSE = (0.300, 0.780, 0.360)
PINCH_CENTER_OFFSET_LOCAL = (0.0, 0.0, -0.006)
TOOL_GRASP_CONFIG = {
    "hammer": {
        "grasp_center_offset": (0.165, 0.020, 0.020),
        "preferred_yaw_offset": 0.0,
        "preferred_orientation_wxyz": (0.6830, 0.6830, -0.1830, -0.1830),
        "default_close_fraction": 0.90,
    },
    "screwdriver": {"grasp_center_offset": (0.063, 0.008, 0.008), "preferred_yaw_offset": 0.0, "default_close_fraction": 0.78},
    "wrench": {"grasp_center_offset": (0.108, 0.020, 0.006), "preferred_yaw_offset": 0.0, "default_close_fraction": 0.86},
    "plier": {"grasp_center_offset": (0.100, 0.020, 0.008), "preferred_yaw_offset": 0.0, "default_close_fraction": 0.82},
    "screw": {"grasp_center_offset": (0.0, 0.0, 0.008), "preferred_yaw_offset": 0.0, "default_close_fraction": 0.76},
}


@dataclass
class MotionBridgeResult:
    success: bool
    failure_reason: str | None
    metrics_log_path: str | None
    metrics: dict[str, Any] | None
    final_pickup_pose: dict[str, float]
    final_place_pose: dict[str, float]
    grasp_action_applied: list[float]
    gripper_command_sent: float
    gripper_command_result: dict[str, Any] | None
    returncode: int
    stdout_tail: str
    stderr_tail: str
    phase_timings: dict[str, float]


def _run_shell(command: str, timeout_sec: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-lc", f"{_overlay_setup_shell()} && {command}"],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
        env=_sanitized_subprocess_env(),
    )


class GazeboMotionBridge:
    def __init__(self, timeout_sec: int = 300, training_motion_mode: str = "full"):
        self.timeout_sec = timeout_sec
        self.gripper_bridge = GazeboGripperBridge()
        self.training_motion_mode = training_motion_mode

    def _parse_gripper_events(self, log_path: str | None) -> dict[str, Any] | None:
        if not log_path:
            return None
        events = []
        prefix = "SIM_TO_REAL_GRIPPER_EVENT "
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if prefix not in line:
                        continue
                    payload = line.split(prefix, 1)[1].strip()
                    events.append(json.loads(payload))
        except Exception:
            return None
        if not events:
            return None
        open_events = [event for event in events if event.get("event") == "gripper_open"]
        close_events = [event for event in events if event.get("event") == "gripper_close"]
        latest_event = events[-1]
        return {
            "success": True,
            "command_topic": latest_event.get("command_topic"),
            "message_type": latest_event.get("message_type"),
            "joint_names": latest_event.get("joint_names"),
            "open_command_result": open_events[0] if open_events else None,
            "close_command_result": close_events[0] if close_events else None,
            "place_open_command_result": open_events[-1] if len(open_events) > 1 else None,
            "moved_detected": any(bool(event.get("moved_detected")) for event in close_events) if close_events else None,
            "close_fraction": close_events[0].get("close_fraction") if close_events else None,
            "close_phase": close_events[0].get("phase_name") if close_events else None,
        }

    def _rotate_xy(self, yaw: float, vector_xy: tuple[float, float]) -> tuple[float, float]:
        x, y = vector_xy
        return (
            (math.cos(yaw) * x) - (math.sin(yaw) * y),
            (math.sin(yaw) * x) + (math.cos(yaw) * y),
        )

    def _pinch_world_offset(self, yaw: float) -> tuple[float, float, float]:
        px, py = self._rotate_xy(yaw, (PINCH_CENTER_OFFSET_LOCAL[0], PINCH_CENTER_OFFSET_LOCAL[1]))
        return (px, py, -PINCH_CENTER_OFFSET_LOCAL[2])

    def _final_pickup_pose(self, selected_tool: dict[str, Any], grasp_action: list[float]) -> dict[str, float]:
        dx, dy, dz, dyaw, _close = [float(v) for v in grasp_action]
        x, y, z = [float(v) for v in selected_tool["position"]]
        qx, qy, qz, qw = [float(v) for v in selected_tool["orientation"]]
        tool_class = str(selected_tool.get("class"))
        grasp_config = TOOL_GRASP_CONFIG.get(tool_class, TOOL_GRASP_CONFIG["hammer"])
        base_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        corrected_yaw = base_yaw + float(grasp_config.get("preferred_yaw_offset", 0.0)) + dyaw
        grasp_center_offset = grasp_config.get("grasp_center_offset", (0.0, 0.0, 0.0))
        grasp_center_dx, grasp_center_dy = self._rotate_xy(
            base_yaw, (float(grasp_center_offset[0]), float(grasp_center_offset[1]))
        )
        pinch_dx, pinch_dy, pinch_dz = self._pinch_world_offset(corrected_yaw)
        world_dx, world_dy = self._rotate_xy(corrected_yaw, (dx, dy))
        z_offset = float(TOOL_CLASS_CONFIG[selected_tool["class"]].get("nominal_grasp_z_offset", 0.0))
        result = {
            "x": x + grasp_center_dx - pinch_dx + world_dx,
            "y": y + grasp_center_dy - pinch_dy + world_dy,
            "z": z + float(grasp_center_offset[2]) + pinch_dz + z_offset + dz,
            "yaw_proxy": corrected_yaw,
            "tool_base_yaw": base_yaw,
            "grasp_center_world": [
                x + grasp_center_dx,
                y + grasp_center_dy,
                z + float(grasp_center_offset[2]),
            ],
        }
        preferred_orientation_wxyz = None
        if not selected_tool.get("disable_preferred_orientation"):
            preferred_orientation_wxyz = grasp_config.get("preferred_orientation_wxyz")
        if preferred_orientation_wxyz is not None:
            result["orientation_xyzw"] = [
                float(preferred_orientation_wxyz[1]),
                float(preferred_orientation_wxyz[2]),
                float(preferred_orientation_wxyz[3]),
                float(preferred_orientation_wxyz[0]),
            ]
        return result

    def _orientation_args(self, prefix: str, orientation_xyzw: list[float] | tuple[float, ...] | None) -> str:
        if orientation_xyzw is None:
            return ""
        qx, qy, qz, qw = [float(value) for value in orientation_xyzw]
        return (
            f"-p use_{prefix}_quaternion:=true "
            f"-p {prefix}_qx:={qx} "
            f"-p {prefix}_qy:={qy} "
            f"-p {prefix}_qz:={qz} "
            f"-p {prefix}_qw:={qw}"
        )

    def execute(
        self,
        selected_tool: dict[str, Any],
        grasp_action: list[float],
        place_pose: tuple[float, float, float] | None = None,
        visual_attachment_mode: bool = False,
        verify_tool_motion: bool = True,
    ) -> MotionBridgeResult:
        timings: dict[str, float] = {}
        final_pickup = self._final_pickup_pose(selected_tool, grasp_action)
        active_place_pose = place_pose or PLACE_POSE
        default_close_fraction = float(
            TOOL_GRASP_CONFIG.get(str(selected_tool.get("class")), {}).get("default_close_fraction", 0.82)
        )
        close_fraction = max(default_close_fraction, min(1.0, float(grasp_action[4])))
        gripper_open_started = time.monotonic()
        open_command_result = self.gripper_bridge.open()
        timings["gripper_execution_s"] = time.monotonic() - gripper_open_started

        previous_log = find_latest_metric_log()
        extra_args = ""
        if self.training_motion_mode == "short":
            extra_args += " -p training_motion_mode:=short"
        if visual_attachment_mode:
            extra_args += " -p max_total_travel_rad:=14.0 -p max_single_joint_delta_rad:=4.2"
        command = (
            f"cd {WORKSPACE_ROOT} && "
            "export MAIRA_ALLOW_EXISTING_SIM=1 && "
            "export PYTHONPATH=/home/zaryab_khan/maira_ws/src/maira_tool_handover${PYTHONPATH:+:$PYTHONPATH} && "
            f"timeout {self.timeout_sec} "
            "python3 -m maira_tool_handover.sim_to_real_motion_sequence_node "
            "--ros-args "
            "-p use_sim_time:=true "
            "-p manual_start_gate:=false "
            "-p enable_gripper:=true "
            "-p gripper_open_fraction:=0.0 "
            f"-p gripper_close_fraction:={close_fraction} "
            "-p gripper_close_phase:=PICK_GRASP_DESCEND "
            "-p gripper_open_at_place:=true "
            f"-p debug_tool_name:={selected_tool['name']} "
            f"-p verify_tool_motion:={'true' if verify_tool_motion else 'false'} "
            f"-p visual_attachment_mode:={'true' if visual_attachment_mode else 'false'} "
            "-p visual_attachment_world_name:=empty "
            f"-p pickup_x:={final_pickup['x']} "
            f"-p pickup_y:={final_pickup['y']} "
            f"-p pickup_z:={final_pickup['z']} "
            f"-p pickup_yaw:={final_pickup['yaw_proxy']} "
            f"{self._orientation_args('pickup', final_pickup.get('orientation_xyzw'))} "
            f"-p place_yaw:={final_pickup['yaw_proxy']} "
            f"{self._orientation_args('place', final_pickup.get('orientation_xyzw'))} "
            f"-p place_x:={active_place_pose[0]} "
            f"-p place_y:={active_place_pose[1]} "
            f"-p place_z:={active_place_pose[2]}"
            f"{extra_args}"
        )
        motion_started = time.monotonic()
        completed = _run_shell(command, timeout_sec=self.timeout_sec + 30.0)
        timings["motion_subprocess_s"] = time.monotonic() - motion_started
        latest_log = find_latest_metric_log()
        metrics = None
        metrics_log_path = None
        parse_error = None
        if latest_log is not None and latest_log != previous_log:
            metrics_log_path = str(latest_log)
            try:
                parsed = parse_log(latest_log)
                metrics = parsed["metrics"]
            except Exception as exc:  # pragma: no cover
                parse_error = repr(exc)
        gripper_command_result = self._parse_gripper_events(metrics_log_path) or {
            "success": open_command_result.get("success"),
            "command_topic": open_command_result.get("command_topic"),
            "message_type": open_command_result.get("message_type"),
            "joint_names": open_command_result.get("joint_names"),
            "open_command_result": open_command_result,
            "close_command_result": None,
            "place_open_command_result": None,
            "moved_detected": open_command_result.get("moved_detected"),
            "close_fraction": close_fraction,
            "close_phase": "PICK_GRASP_DESCEND",
        }
        success = bool(metrics and metrics.get("success") is True)
        phase_metrics = (metrics or {}).get("phase_timings") or []
        trajectory_durations = [
            float(item.get("trajectory_duration") or 0.0)
            for item in phase_metrics
            if item.get("trajectory_duration") is not None
        ]
        phase_durations = [
            float(item.get("duration") or 0.0)
            for item in phase_metrics
            if item.get("duration") is not None
        ]
        timings["motion_execution_s"] = float(sum(trajectory_durations))
        timings["motion_planning_s"] = float(
            max(0.0, sum(phase_durations) - timings["motion_execution_s"])
        )
        failure_reason = None
        if not success:
            if completed.returncode == 124:
                failure_reason = "timeout"
            elif parse_error is not None:
                failure_reason = "metrics_parse_failed"
            elif completed.returncode != 0:
                failure_reason = "execution_failed"
            else:
                failure_reason = "planning_failed"
        return MotionBridgeResult(
            success=success,
            failure_reason=failure_reason,
            metrics_log_path=metrics_log_path,
            metrics=metrics,
            final_pickup_pose=final_pickup,
            final_place_pose={
                "x": float(active_place_pose[0]),
                "y": float(active_place_pose[1]),
                "z": float(active_place_pose[2]),
            },
            grasp_action_applied=[float(v) for v in grasp_action],
            gripper_command_sent=close_fraction,
            gripper_command_result=gripper_command_result,
            returncode=completed.returncode,
            stdout_tail=completed.stdout[-4000:],
            stderr_tail=completed.stderr[-4000:],
            phase_timings=timings,
        )

    @staticmethod
    def to_dict(result: MotionBridgeResult) -> dict[str, Any]:
        return {
            "success": result.success,
            "failure_reason": result.failure_reason,
            "metrics_log_path": result.metrics_log_path,
            "metrics": result.metrics,
            "final_pickup_pose": result.final_pickup_pose,
            "final_place_pose": result.final_place_pose,
            "grasp_action_applied": result.grasp_action_applied,
            "gripper_command_sent": result.gripper_command_sent,
            "gripper_command_result": result.gripper_command_result,
            "returncode": result.returncode,
            "stdout_tail": result.stdout_tail,
            "stderr_tail": result.stderr_tail,
            "phase_timings": result.phase_timings,
        }
