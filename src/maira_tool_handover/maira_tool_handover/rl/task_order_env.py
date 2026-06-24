from __future__ import annotations

from typing import Any

import numpy as np

from maira_tool_handover.rl.rewards import compute_ordering_reward
from maira_tool_handover.rl.rl_config import (
    ACTION_SKIP,
    GYMNASIUM_AVAILABLE,
    OBJECT_TYPES,
    OBJECT_TYPE_TO_ID,
    OrderingEpisodeSummary,
    gym,
    seeded_rng,
    spaces,
)


class MairaTaskOrderingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, fixed_order: bool = False, requested_objects=None, max_steps: int = 12, seed: int | None = None):
        super().__init__()
        self.fixed_order = fixed_order
        self.requested_objects = list(requested_objects or OBJECT_TYPES[:3])
        self.max_steps = max_steps
        self.default_seed = seed
        self.rng = seeded_rng(seed)
        self.robot_xy = np.zeros(2, dtype=np.float32)
        self.object_xy = np.zeros((len(OBJECT_TYPES), 2), dtype=np.float32)
        self.remaining = np.zeros(len(OBJECT_TYPES), dtype=np.float32)
        self.done_flags = np.zeros(len(OBJECT_TYPES), dtype=np.float32)
        self.difficulty = np.zeros(len(OBJECT_TYPES), dtype=np.float32)
        self.risk = np.zeros(len(OBJECT_TYPES), dtype=np.float32)
        self.retry_count = np.zeros(len(OBJECT_TYPES), dtype=np.float32)
        self.success_history = np.zeros(len(OBJECT_TYPES), dtype=np.float32)
        self.current_order_index = 0
        self.step_count = 0
        self.last_summary: OrderingEpisodeSummary | None = None
        self.cumulative_distance = 0.0
        self.cumulative_joint_cost = 0.0
        self.cumulative_joint_cost_squared = 0.0
        self.latency_ms = 0.0
        self.ambiguity_mode = False
        self.ambiguity_target_idx = None

        per_object_features = 7
        obs_size = 2 + (len(OBJECT_TYPES) * per_object_features)
        self.observation_space = spaces.Box(
            low=-np.ones(obs_size, dtype=np.float32) * 10.0,
            high=np.ones(obs_size, dtype=np.float32) * 10.0,
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(len(OBJECT_TYPES) + 1)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self.rng = seeded_rng(seed)
        elif self.default_seed is not None:
            self.rng = seeded_rng(self.default_seed + self.step_count)

        self.robot_xy = np.array([0.35, 0.30], dtype=np.float32)
        self.object_xy = self.rng.uniform(low=[0.20, -0.10], high=[0.85, 0.85], size=(len(OBJECT_TYPES), 2)).astype(np.float32)
        self.remaining[:] = 0.0
        for name in self.requested_objects:
            self.remaining[OBJECT_TYPE_TO_ID[name]] = 1.0
        self.done_flags[:] = 0.0
        self.difficulty = self.rng.uniform(0.2, 0.95, size=len(OBJECT_TYPES)).astype(np.float32)
        self.risk = self.rng.uniform(0.05, 0.80, size=len(OBJECT_TYPES)).astype(np.float32)
        self.retry_count[:] = 0.0
        self.success_history[:] = 0.0
        self.current_order_index = 0
        self.step_count = 0
        self.cumulative_distance = 0.0
        self.cumulative_joint_cost = 0.0
        self.cumulative_joint_cost_squared = 0.0
        self.latency_ms = float(self.rng.uniform(3.0, 12.0))
        self.ambiguity_mode = bool(self.rng.random() < 0.25)
        remaining_idxs = [OBJECT_TYPE_TO_ID[name] for name in self.requested_objects]
        self.ambiguity_target_idx = int(self.rng.choice(remaining_idxs)) if remaining_idxs else None
        self.last_summary = None
        obs = self._observation()
        return (obs, {}) if GYMNASIUM_AVAILABLE else (obs, {})

    def step(self, action):
        action = int(action)
        self.step_count += 1
        action_name = OBJECT_TYPES[action] if action < len(OBJECT_TYPES) else "skip"
        fixed_order_violation = False
        dropped = False
        blocked = False
        unnecessary_retry = False
        retrieval_success = False

        target_idx = action if action < len(OBJECT_TYPES) else None
        if target_idx is None:
            travel_distance = 0.2
            blocked = True
        else:
            target_requested = bool(self.remaining[target_idx] > 0.5)
            target_done = bool(self.done_flags[target_idx] > 0.5)
            if not target_requested or target_done:
                unnecessary_retry = True
            expected_idx = None
            if self.fixed_order and self.current_order_index < len(self.requested_objects):
                expected_idx = OBJECT_TYPE_TO_ID[self.requested_objects[self.current_order_index]]
                fixed_order_violation = target_idx != expected_idx

            travel_distance = float(np.linalg.norm(self.object_xy[target_idx] - self.robot_xy))
            success_probability = max(
                0.05,
                0.95 - (0.45 * float(self.difficulty[target_idx])) - (0.25 * float(self.risk[target_idx])) - (0.07 * float(self.retry_count[target_idx])),
            )
            if fixed_order_violation:
                success_probability *= 0.35
            blocked = bool(self.rng.random() < (0.05 + 0.30 * float(self.risk[target_idx])))
            retrieval_success = bool((not blocked) and target_requested and (not target_done) and self.rng.random() < success_probability)
            dropped = bool(retrieval_success and self.rng.random() < (0.05 + 0.15 * float(self.difficulty[target_idx])))
            retrieval_success = retrieval_success and not dropped

            self.robot_xy = self.object_xy[target_idx].copy()
            self.cumulative_distance += travel_distance
            joint_cost_proxy = (travel_distance * 8.0) + (float(self.difficulty[target_idx]) * 2.5) + (float(self.risk[target_idx]) * 1.5)
            self.cumulative_joint_cost += joint_cost_proxy
            self.cumulative_joint_cost_squared += joint_cost_proxy * joint_cost_proxy
            if retrieval_success:
                self.done_flags[target_idx] = 1.0
                self.remaining[target_idx] = 0.0
                self.success_history[target_idx] += 1.0
                if self.fixed_order and not fixed_order_violation:
                    self.current_order_index += 1
            else:
                self.retry_count[target_idx] += 1.0

        completed_all = bool(np.all(self.remaining <= 0.5))
        reward = compute_ordering_reward(
            retrieval_success=retrieval_success,
            completed_all=completed_all,
            dropped=dropped,
            blocked=blocked,
            step_cost=1.0,
            travel_distance=travel_distance,
            unnecessary_retry=unnecessary_retry,
            fixed_order_violation=fixed_order_violation,
        )
        terminated = completed_all
        truncated = self.step_count >= self.max_steps and not terminated
        order_violations = int(fixed_order_violation)
        failures = int((not retrieval_success) and (action_name != "skip"))
        retries = int(np.sum(self.retry_count))
        sequencing_accuracy = 0.0
        if self.fixed_order and self.requested_objects:
            sequencing_accuracy = float(self.current_order_index) / float(len(self.requested_objects))
        elif self.requested_objects:
            sequencing_accuracy = float(np.mean(self.done_flags[np.array([OBJECT_TYPE_TO_ID[name] for name in self.requested_objects], dtype=np.int32)]))
        ambiguity_success = bool(self.ambiguity_mode and target_idx == self.ambiguity_target_idx and retrieval_success)
        self.last_summary = OrderingEpisodeSummary(
            total_reward=reward,
            completion_rate=float(np.mean(self.done_flags[np.array([OBJECT_TYPE_TO_ID[name] for name in self.requested_objects], dtype=np.int32)])),
            completed_all=completed_all,
            total_distance=self.cumulative_distance,
            failures=failures,
            retries=retries,
            steps=self.step_count,
            order_violations=order_violations,
            joint_cost_proxy=self.cumulative_joint_cost,
            joint_cost_squared_proxy=self.cumulative_joint_cost_squared,
            makespan_proxy=0.75 * float(self.step_count),
            path_length_proxy=self.cumulative_distance,
            force_proxy=float(dropped) * 0.8,
            tracking_error_proxy=float(self.risk[target_idx]) if target_idx is not None else 0.5,
            smoothness_proxy=float(np.mean(self.retry_count)) * 0.1,
            latency_ms=self.latency_ms,
            sequencing_accuracy=sequencing_accuracy,
            ambiguity_success=ambiguity_success,
        )
        info = {
            "action_name": action_name,
            "selected_object": action_name,
            "retrieval_success": retrieval_success,
            "completed_all": completed_all,
            "blocked": blocked,
            "dropped": dropped,
            "fixed_order_violation": fixed_order_violation,
            "path_distance": travel_distance,
            "cumulative_distance": self.cumulative_distance,
            "makespan_proxy": 0.75 * float(self.step_count),
            "joint_cost_proxy": self.cumulative_joint_cost,
            "joint_cost_squared_proxy": self.cumulative_joint_cost_squared,
            "order_violation": fixed_order_violation,
            "sequencing_accuracy": sequencing_accuracy,
            "success": retrieval_success,
            "retry_count": retries,
            "ambiguity_success": ambiguity_success,
            "latency_ms": self.latency_ms,
            "summary": self.last_summary,
        }
        return self._observation(), reward, terminated, truncated, info

    def _observation(self):
        values = [float(self.robot_xy[0]), float(self.robot_xy[1])]
        for idx in range(len(OBJECT_TYPES)):
            distance = float(np.linalg.norm(self.object_xy[idx] - self.robot_xy))
            place_distance = float(np.linalg.norm(self.object_xy[idx] - np.array([0.30, 0.78], dtype=np.float32)))
            values.extend(
                [
                    float(self.remaining[idx]),
                    float(self.done_flags[idx]),
                    float(self.difficulty[idx]),
                    float(distance),
                    float(place_distance),
                    float(self.retry_count[idx]),
                    float(self.risk[idx]),
                ]
            )
        return np.asarray(values, dtype=np.float32)
