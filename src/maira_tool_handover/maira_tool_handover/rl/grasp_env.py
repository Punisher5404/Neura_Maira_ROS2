from __future__ import annotations

from typing import Any

import numpy as np

from maira_tool_handover.rl.rewards import compute_grasp_reward
from maira_tool_handover.rl.rl_config import (
    GYMNASIUM_AVAILABLE,
    GraspEpisodeSummary,
    OBJECT_TYPES,
    angle_wrap,
    gym,
    l2_norm,
    seeded_rng,
    spaces,
)


class MairaGraspTuningEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, max_steps: int = 6, seed: int | None = None):
        super().__init__()
        self.max_steps = max_steps
        self.default_seed = seed
        self.rng = seeded_rng(seed)
        self.object_type_id = 0
        self.offset_xyz = np.zeros(3, dtype=np.float32)
        self.yaw_error = 0.0
        self.gripper_command = 0.0
        self.contact = False
        self.object_height_before = 0.0
        self.object_height_after = 0.0
        self.slip_flag = False
        self.fall_flag = False
        self.step_count = 0
        self.last_summary: GraspEpisodeSummary | None = None
        self.history: list[np.ndarray] = []
        self.correction_history: list[float] = []
        self.force_history: list[float] = []
        self.cumulative_path_length = 0.0
        self.cumulative_joint_cost = 0.0
        self.cumulative_joint_cost_squared = 0.0
        self.latency_ms = 0.0

        self.observation_space = spaces.Box(
            low=np.array(
                [0.0, -0.10, -0.10, -0.05, -1.0, -0.10, -0.05, -1.0, 0.0, 0.0, 0.0, 0.0],
                dtype=np.float32,
            ),
            high=np.array(
                [float(len(OBJECT_TYPES) - 1), 0.10, 0.10, 0.05, 1.0, 0.10, 0.05, 1.0, 1.2, 1.0, 1.0, 1.0],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-0.02, -0.02, -0.01, -0.35, 0.0], dtype=np.float32),
            high=np.array([0.02, 0.02, 0.01, 0.35, 1.2], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self.rng = seeded_rng(seed)
        elif self.default_seed is not None:
            self.rng = seeded_rng(self.default_seed + self.step_count)

        self.object_type_id = int(self.rng.integers(0, len(OBJECT_TYPES)))
        self.offset_xyz = self.rng.uniform(
            low=np.array([-0.018, -0.018, -0.008], dtype=np.float32),
            high=np.array([0.018, 0.018, 0.008], dtype=np.float32),
        ).astype(np.float32)
        self.yaw_error = float(self.rng.uniform(-0.30, 0.30))
        self.gripper_command = 0.0
        self.contact = False
        self.object_height_before = float(self.rng.uniform(0.0, 0.01))
        self.object_height_after = self.object_height_before
        self.slip_flag = False
        self.fall_flag = False
        self.step_count = 0
        self.history = []
        self.correction_history = []
        self.force_history = []
        self.cumulative_path_length = 0.0
        self.cumulative_joint_cost = 0.0
        self.cumulative_joint_cost_squared = 0.0
        self.latency_ms = float(self.rng.uniform(2.0, 7.0))
        self.last_summary = None
        obs = self._observation()
        return (obs, {}) if GYMNASIUM_AVAILABLE else (obs, {})

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).clip(self.action_space.low, self.action_space.high)
        self.history.append(action.copy())
        self.step_count += 1

        self.command_local_grasp_adjustment(action[:4])
        self.command_gripper(float(action[4]))
        self.cumulative_path_length += float(np.linalg.norm(action[:3]))
        self.cumulative_joint_cost += l2_norm(action[:4]) * 5.0
        self.cumulative_joint_cost_squared += float(np.sum(np.square(action[:4]))) * 5.0

        between_prongs = self._is_between_prongs()
        self.contact = self.read_contact_state(between_prongs)
        mini_lift_success, stable_after_lift, jumped = self.perform_mini_lift()

        correction_mag = l2_norm(action[:4])
        self.correction_history.append(correction_mag)
        force_proxy = max(0.0, float(action[4])) * (1.0 if self.contact else 0.0)
        self.force_history.append(force_proxy)
        self.fall_flag = bool(not mini_lift_success and self.contact and correction_mag > 0.035)
        self.slip_flag = bool(self.contact and not mini_lift_success and not self.fall_flag)

        reward = compute_grasp_reward(
            between_prongs=between_prongs,
            contact=self.contact,
            mini_lift_success=mini_lift_success,
            stable_after_lift=stable_after_lift,
            fell=self.fall_flag,
            jumped=jumped,
            correction_xyzdyaw=action[:4],
            gripper_close=float(action[4]),
        )

        terminated = bool(mini_lift_success or self.fall_flag or jumped)
        truncated = bool(self.step_count >= self.max_steps and not terminated)

        failure_reason = "none"
        if self.fall_flag:
            failure_reason = "fell"
        elif jumped:
            failure_reason = "jumped"
        elif truncated:
            failure_reason = "max_steps"
        elif not self.contact and self.step_count >= self.max_steps:
            failure_reason = "no_contact"

        self.last_summary = GraspEpisodeSummary(
            total_reward=reward,
            success=mini_lift_success,
            contact=self.contact,
            between_prongs=between_prongs,
            mini_lift_success=mini_lift_success,
            fell=self.fall_flag,
            jumped=jumped,
            mean_correction=float(np.mean([l2_norm(item[:4]) for item in self.history])) if self.history else 0.0,
            excessive_grip=bool(float(action[4]) > 1.0),
            failure_reason=failure_reason,
            joint_cost_proxy=self.cumulative_joint_cost,
            joint_cost_squared_proxy=self.cumulative_joint_cost_squared,
            makespan_proxy=0.20 * float(self.step_count),
            path_length_proxy=self.cumulative_path_length,
            force_proxy=sum(self.force_history),
            peak_force_proxy=max(self.force_history) if self.force_history else 0.0,
            average_force_proxy=float(np.mean(self.force_history)) if self.force_history else 0.0,
            tracking_error_proxy=abs(float(self.offset_xyz[1])) + abs(float(self.offset_xyz[2])) + abs(float(self.yaw_error)) * 0.1,
            smoothness_proxy=float(np.mean(np.abs(np.diff(self.correction_history)))) if len(self.correction_history) > 1 else 0.0,
            latency_ms=self.latency_ms,
        )
        info = {
            "summary": self.last_summary,
            "object_type": OBJECT_TYPES[self.object_type_id],
            "mini_lift_success": mini_lift_success,
            "between_prongs": between_prongs,
            "contact": self.contact,
            "failure_reason": failure_reason,
            "joint_cost_proxy": self.cumulative_joint_cost,
            "joint_cost_squared_proxy": self.cumulative_joint_cost_squared,
            "makespan_proxy": 0.20 * float(self.step_count),
            "path_length_proxy": self.cumulative_path_length,
            "force_proxy": sum(self.force_history),
            "tracking_error_proxy": abs(float(self.offset_xyz[1])) + abs(float(self.offset_xyz[2])) + abs(float(self.yaw_error)) * 0.1,
            "smoothness_proxy": float(np.mean(np.abs(np.diff(self.correction_history)))) if len(self.correction_history) > 1 else 0.0,
            "latency_ms": self.latency_ms,
            "success": mini_lift_success,
        }
        return self._observation(), reward, terminated, truncated, info

    def _observation(self):
        handle_axis = np.array([np.cos(self.yaw_error), np.sin(self.yaw_error)], dtype=np.float32)
        obs = np.array(
            [
                float(self.object_type_id),
                float(self.offset_xyz[0]),
                float(self.offset_xyz[1]),
                float(self.offset_xyz[2]),
                float(handle_axis[0]),
                float(handle_axis[1]),
                float(self.offset_xyz[1]),
                float(self.offset_xyz[2]),
                float(self.gripper_command),
                1.0 if self.contact else 0.0,
                float(self.object_height_before),
                float(self.object_height_after),
            ],
            dtype=np.float32,
        )
        return obs

    def _is_between_prongs(self):
        lateral_ok = abs(float(self.offset_xyz[1])) <= 0.006
        vertical_ok = abs(float(self.offset_xyz[2])) <= 0.004
        yaw_ok = abs(self.yaw_error) <= 0.14
        return bool(lateral_ok and vertical_ok and yaw_ok)

    def reset_gazebo_scene(self):
        return None

    def read_object_pose(self):
        return {
            "object_type_id": self.object_type_id,
            "offset_xyz": self.offset_xyz.copy(),
            "yaw_error": self.yaw_error,
        }

    def command_local_grasp_adjustment(self, adjustment):
        adjustment = np.asarray(adjustment, dtype=np.float32)
        self.offset_xyz[:2] -= adjustment[:2]
        self.offset_xyz[2] -= adjustment[2]
        self.yaw_error = angle_wrap(self.yaw_error - float(adjustment[3]))

    def command_gripper(self, command):
        self.gripper_command = float(command)

    def perform_mini_lift(self):
        centered_score = max(0.0, 1.0 - (abs(float(self.offset_xyz[1])) / 0.02))
        vertical_score = max(0.0, 1.0 - (abs(float(self.offset_xyz[2])) / 0.01))
        yaw_score = max(0.0, 1.0 - (abs(float(self.yaw_error)) / 0.35))
        close_score = max(0.0, 1.0 - abs(self.gripper_command - 0.82))
        success_probability = 0.15 + (0.25 * centered_score) + (0.20 * vertical_score) + (0.15 * yaw_score) + (0.20 * close_score)
        success_probability = min(success_probability, 0.98)
        mini_lift_success = bool(self.contact and self.rng.random() < success_probability)
        jumped = bool(self.contact and self.gripper_command > 1.05 and self.rng.random() < 0.15)
        if mini_lift_success:
            self.object_height_after = self.object_height_before + float(self.rng.uniform(0.045, 0.055))
        elif jumped:
            self.object_height_after = self.object_height_before + float(self.rng.uniform(0.08, 0.15))
        else:
            self.object_height_after = self.object_height_before + float(self.rng.uniform(-0.01, 0.01))
        stable_after_lift = bool(mini_lift_success and abs(self.object_height_after - (self.object_height_before + 0.05)) < 0.015)
        return mini_lift_success, stable_after_lift, jumped

    def read_contact_state(self, between_prongs: bool):
        grip_window = 0.35 <= self.gripper_command <= 1.05
        contact_probability = 0.20 + (0.50 if between_prongs else 0.0) + (0.20 if grip_window else -0.15)
        contact_probability = max(0.0, min(contact_probability, 0.95))
        return bool(self.rng.random() < contact_probability)

    def read_object_lift_result(self):
        return {
            "before": self.object_height_before,
            "after": self.object_height_after,
            "fell": self.fall_flag,
            "slipped": self.slip_flag,
        }
