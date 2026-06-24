from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _pose_to_dict(pose: Any) -> dict[str, Any] | None:
    if pose is None:
        return None
    return {
        "position": {
            "x": float(pose.position.x),
            "y": float(pose.position.y),
            "z": float(pose.position.z),
        },
        "orientation": {
            "x": float(pose.orientation.x),
            "y": float(pose.orientation.y),
            "z": float(pose.orientation.z),
            "w": float(pose.orientation.w),
        },
    }


def _pose_position(pose_dict: dict[str, Any]) -> tuple[float, float, float]:
    pos = pose_dict["position"]
    return float(pos["x"]), float(pos["y"]), float(pos["z"])


def _pose_quaternion(pose_dict: dict[str, Any]) -> tuple[float, float, float, float]:
    ori = pose_dict["orientation"]
    return float(ori["x"]), float(ori["y"]), float(ori["z"]), float(ori["w"])


def _quat_angle_error(current_q: tuple[float, float, float, float], target_q: tuple[float, float, float, float]) -> float | None:
    current_norm = math.sqrt(sum(value * value for value in current_q))
    target_norm = math.sqrt(sum(value * value for value in target_q))
    if current_norm <= 1.0e-9 or target_norm <= 1.0e-9:
        return None
    current = tuple(value / current_norm for value in current_q)
    target = tuple(value / target_norm for value in target_q)
    dot = abs(sum(a * b for a, b in zip(current, target)))
    dot = max(-1.0, min(1.0, dot))
    return 2.0 * math.acos(dot)


def _position_error(current_pose: dict[str, Any], target_pose: dict[str, Any]) -> float:
    cx, cy, cz = _pose_position(current_pose)
    tx, ty, tz = _pose_position(target_pose)
    dx = tx - cx
    dy = ty - cy
    dz = tz - cz
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _orientation_error(current_pose: dict[str, Any], target_pose: dict[str, Any]) -> float | None:
    return _quat_angle_error(_pose_quaternion(current_pose), _pose_quaternion(target_pose))


def _safe_mean(values: list[float]) -> float | None:
    return float(statistics.fmean(values)) if values else None


@dataclass
class MetricSample:
    timestamp: float
    joint_positions: list[float]
    tcp_pose: dict[str, Any] | None
    target_pose: dict[str, Any] | None
    phase_name: str | None


@dataclass
class PhaseEvent:
    phase_name: str
    event_type: str
    timestamp: float
    target_pose: dict[str, Any] | None = None
    selected_joints: list[float] | None = None
    trajectory_duration: float | None = None
    final_position_error: float | None = None
    final_orientation_error: float | None = None
    success: bool | None = None


@dataclass
class GazeboMetricRecorder:
    joint_names: list[str]
    tcp_link: str
    target_frame: str
    samples: list[MetricSample] = field(default_factory=list)
    phase_events: list[PhaseEvent] = field(default_factory=list)
    current_target_pose: dict[str, Any] | None = None
    current_phase_name: str | None = None
    episode_started_at: float | None = None
    first_command_received_at: float | None = None
    first_trajectory_sent_at: float | None = None
    episode_finished_at: float | None = None
    episode_success: bool | None = None

    def start_episode(self, timestamp: float):
        self.episode_started_at = float(timestamp)

    def mark_first_command_received(self, timestamp: float):
        if self.first_command_received_at is None:
            self.first_command_received_at = float(timestamp)

    def mark_first_trajectory_sent(self, timestamp: float):
        if self.first_trajectory_sent_at is None:
            self.first_trajectory_sent_at = float(timestamp)

    def start_phase(self, phase_name: str, timestamp: float, target_pose: Any = None):
        self.current_phase_name = phase_name
        self.current_target_pose = _pose_to_dict(target_pose)
        self.phase_events.append(
            PhaseEvent(
                phase_name=phase_name,
                event_type="phase_start",
                timestamp=float(timestamp),
                target_pose=self.current_target_pose,
            )
        )

    def end_phase(
        self,
        phase_name: str,
        timestamp: float,
        target_pose: Any = None,
        selected_joints: list[float] | None = None,
        trajectory_duration: float | None = None,
        final_position_error: float | None = None,
        final_orientation_error: float | None = None,
        success: bool | None = None,
    ):
        target_pose_dict = _pose_to_dict(target_pose) or self.current_target_pose
        self.phase_events.append(
            PhaseEvent(
                phase_name=phase_name,
                event_type="phase_end",
                timestamp=float(timestamp),
                target_pose=target_pose_dict,
                selected_joints=list(selected_joints) if selected_joints is not None else None,
                trajectory_duration=float(trajectory_duration) if trajectory_duration is not None else None,
                final_position_error=float(final_position_error) if final_position_error is not None else None,
                final_orientation_error=float(final_orientation_error) if final_orientation_error is not None else None,
                success=success,
            )
        )
        self.current_phase_name = None
        self.current_target_pose = None

    def finish_episode(self, timestamp: float, success: bool):
        self.episode_finished_at = float(timestamp)
        self.episode_success = bool(success)

    def record_sample(self, timestamp: float, joint_positions: list[float], tcp_pose: Any = None):
        self.samples.append(
            MetricSample(
                timestamp=float(timestamp),
                joint_positions=[float(value) for value in joint_positions],
                tcp_pose=_pose_to_dict(tcp_pose),
                target_pose=self.current_target_pose,
                phase_name=self.current_phase_name,
            )
        )

    def to_event_payload(self, event_type: str, timestamp: float, **fields):
        payload = {
            "event": event_type,
            "timestamp": float(timestamp),
            "tcp_link": self.tcp_link,
            "target_frame": self.target_frame,
        }
        payload.update(fields)
        return payload

    def compute_metrics(self) -> dict[str, Any]:
        joint_cost = 0.0
        joint_cost_squared = 0.0
        tcp_path_length = 0.0
        tcp_path_segments = 0
        joint_deltas = []
        velocity_change_accum = 0.0
        jerk_proxy = 0.0
        tracking_position_errors = []
        tracking_orientation_errors = []
        previous_velocity = None
        previous_acceleration = None

        for current, nxt in zip(self.samples, self.samples[1:]):
            joint_delta = [
                float(goal) - float(start)
                for goal, start in zip(nxt.joint_positions, current.joint_positions)
            ]
            joint_deltas.extend(abs(value) for value in joint_delta)
            joint_cost += sum(abs(value) for value in joint_delta)
            joint_cost_squared += sum(value * value for value in joint_delta)

            dt = max(nxt.timestamp - current.timestamp, 1.0e-6)
            velocity = [value / dt for value in joint_delta]
            if previous_velocity is not None:
                acceleration = [
                    (new - old) / dt for new, old in zip(velocity, previous_velocity)
                ]
                velocity_change_accum += sum(abs(value) for value in acceleration)
                if previous_acceleration is not None:
                    jerk = [
                        (new - old) / dt
                        for new, old in zip(acceleration, previous_acceleration)
                    ]
                    jerk_proxy += sum(abs(value) for value in jerk)
                previous_acceleration = acceleration
            previous_velocity = velocity

            if current.tcp_pose is not None and nxt.tcp_pose is not None:
                cpos = _pose_position(current.tcp_pose)
                npos = _pose_position(nxt.tcp_pose)
                dx = npos[0] - cpos[0]
                dy = npos[1] - cpos[1]
                dz = npos[2] - cpos[2]
                tcp_path_length += math.sqrt(dx * dx + dy * dy + dz * dz)
                tcp_path_segments += 1

            if nxt.tcp_pose is not None and nxt.target_pose is not None:
                tracking_position_errors.append(
                    _position_error(nxt.tcp_pose, nxt.target_pose)
                )
                orientation_error = _orientation_error(nxt.tcp_pose, nxt.target_pose)
                if orientation_error is not None:
                    tracking_orientation_errors.append(orientation_error)

        final_phase_end = next(
            (event for event in reversed(self.phase_events) if event.event_type == "phase_end"),
            None,
        )
        makespan = None
        if self.first_command_received_at is not None and self.episode_finished_at is not None:
            makespan = self.episode_finished_at - self.first_command_received_at

        operational_latency = None
        if self.first_command_received_at is not None and self.first_trajectory_sent_at is not None:
            operational_latency = self.first_trajectory_sent_at - self.first_command_received_at

        phase_timings = []
        phase_start_times = {
            event.phase_name: event.timestamp
            for event in self.phase_events
            if event.event_type == "phase_start"
        }
        for event in self.phase_events:
            if event.event_type != "phase_end":
                continue
            start_timestamp = phase_start_times.get(event.phase_name)
            phase_timings.append(
                {
                    "phase_name": event.phase_name,
                    "start_time": start_timestamp,
                    "end_time": event.timestamp,
                    "duration": (
                        float(event.timestamp - start_timestamp)
                        if start_timestamp is not None
                        else None
                    ),
                    "trajectory_duration": event.trajectory_duration,
                    "success": event.success,
                    "target_pose": event.target_pose,
                    "selected_joints": event.selected_joints,
                    "final_position_error": event.final_position_error,
                    "final_orientation_error": event.final_orientation_error,
                }
            )

        return {
            "source": "gazebo_real" if self.samples else "log_only",
            "joint_cost": float(joint_cost),
            "joint_cost_squared": float(joint_cost_squared),
            "makespan": makespan,
            "task_completion_time": makespan,
            "tcp_path_length": float(tcp_path_length) if tcp_path_segments > 0 else None,
            "tracking_error": {
                "mean_position_error_m": _safe_mean(tracking_position_errors),
                "max_position_error_m": max(tracking_position_errors) if tracking_position_errors else None,
                "final_position_error_m": (
                    float(final_phase_end.final_position_error)
                    if final_phase_end and final_phase_end.final_position_error is not None
                    else None
                ),
                "mean_orientation_error_rad": _safe_mean(tracking_orientation_errors),
                "max_orientation_error_rad": max(tracking_orientation_errors) if tracking_orientation_errors else None,
                "final_orientation_error_rad": (
                    float(final_phase_end.final_orientation_error)
                    if final_phase_end and final_phase_end.final_orientation_error is not None
                    else None
                ),
            },
            "smoothness": {
                "mean_joint_delta": _safe_mean(joint_deltas),
                "max_joint_delta": max(joint_deltas) if joint_deltas else None,
                "cumulative_joint_velocity_change": float(velocity_change_accum),
                "jerk_proxy": float(jerk_proxy),
            },
            "operational_latency_s": operational_latency,
            "force_available": False,
            "cumulative_force": None,
            "peak_force": None,
            "average_force_during_contact": None,
            "success": self.episode_success,
            "phase_timings": phase_timings,
            "sample_count": len(self.samples),
        }


def parse_metric_events_from_log(path: Path) -> list[dict[str, Any]]:
    events = []
    prefix = "SIM_TO_REAL_METRIC_EVENT "
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if prefix not in line:
                continue
            payload = line.split(prefix, 1)[1].strip()
            try:
                events.append(json.loads(payload))
            except json.JSONDecodeError:
                continue
    return events


def extract_completed_metrics_from_log(path: Path) -> dict[str, Any] | None:
    events = parse_metric_events_from_log(path)
    for event in reversed(events):
        if event.get("event") == "episode_complete" and isinstance(event.get("metrics"), dict):
            return event["metrics"]
    return None


def build_recorder_from_events(path: Path) -> GazeboMetricRecorder | None:
    events = parse_metric_events_from_log(path)
    if not events:
        return None
    recorder = GazeboMetricRecorder(
        joint_names=[],
        tcp_link=events[0].get("tcp_link", "rg6_grasp_frame"),
        target_frame=events[0].get("target_frame", "world"),
    )
    for event in events:
        timestamp = float(event["timestamp"])
        event_type = event["event"]
        if event_type == "episode_start":
            recorder.start_episode(timestamp)
        elif event_type == "first_command_received":
            recorder.mark_first_command_received(timestamp)
        elif event_type == "first_trajectory_sent":
            recorder.mark_first_trajectory_sent(timestamp)
        elif event_type == "phase_start":
            recorder.start_phase(
                event.get("phase_name", "unknown"),
                timestamp,
                target_pose=_dict_to_pose_like(event.get("target_pose")),
            )
        elif event_type == "phase_end":
            recorder.end_phase(
                event.get("phase_name", "unknown"),
                timestamp,
                target_pose=_dict_to_pose_like(event.get("target_pose")),
                selected_joints=event.get("selected_joints"),
                trajectory_duration=event.get("trajectory_duration"),
                final_position_error=event.get("final_position_error"),
                final_orientation_error=event.get("final_orientation_error"),
                success=event.get("success"),
            )
        elif event_type == "sample":
            recorder.samples.append(
                MetricSample(
                    timestamp=timestamp,
                    joint_positions=[float(value) for value in event.get("joint_positions", [])],
                    tcp_pose=event.get("tcp_pose"),
                    target_pose=event.get("target_pose"),
                    phase_name=event.get("phase_name"),
                )
            )
        elif event_type == "episode_complete":
            recorder.finish_episode(timestamp, True)
        elif event_type == "episode_failed":
            recorder.finish_episode(timestamp, False)
    return recorder


class _DictPoseLike:
    def __init__(self, pose_dict: dict[str, Any]):
        self.position = type("Pos", (), pose_dict["position"])()
        self.orientation = type("Ori", (), pose_dict["orientation"])()


def _dict_to_pose_like(pose_dict: dict[str, Any] | None):
    if pose_dict is None:
        return None
    return _DictPoseLike(pose_dict)
