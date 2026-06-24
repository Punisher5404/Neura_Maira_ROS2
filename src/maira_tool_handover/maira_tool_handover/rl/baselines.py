from __future__ import annotations

import numpy as np

from maira_tool_handover.rl.rl_config import ACTION_SKIP, OBJECT_TYPES


def random_ordering_policy(env):
    return env.action_space.sample()


def fixed_user_order_policy(env):
    for name in env.requested_objects:
        idx = OBJECT_TYPES.index(name)
        if env.remaining[idx] > 0.5:
            return idx
    return ACTION_SKIP


def nearest_object_first_policy(env):
    candidates = [idx for idx in range(len(OBJECT_TYPES)) if env.remaining[idx] > 0.5]
    if not candidates:
        return ACTION_SKIP
    return min(candidates, key=lambda idx: float(np.linalg.norm(env.object_xy[idx] - env.robot_xy)))


def lowest_grasp_risk_first_policy(env):
    candidates = [idx for idx in range(len(OBJECT_TYPES)) if env.remaining[idx] > 0.5]
    if not candidates:
        return ACTION_SKIP
    return min(candidates, key=lambda idx: float(env.difficulty[idx] + env.risk[idx]))


def weighted_heuristic_policy(env):
    candidates = [idx for idx in range(len(OBJECT_TYPES)) if env.remaining[idx] > 0.5]
    if not candidates:
        return ACTION_SKIP
    return min(
        candidates,
        key=lambda idx: float(
            0.45 * np.linalg.norm(env.object_xy[idx] - env.robot_xy)
            + 0.35 * env.difficulty[idx]
            + 0.20 * env.risk[idx]
        ),
    )


def greedy_time_heuristic_policy(env):
    candidates = [idx for idx in range(len(OBJECT_TYPES)) if env.remaining[idx] > 0.5]
    if not candidates:
        return ACTION_SKIP
    return min(
        candidates,
        key=lambda idx: float(
            np.linalg.norm(env.object_xy[idx] - env.robot_xy)
            + (1.5 * env.difficulty[idx])
            + (0.8 * env.risk[idx])
            + (0.4 * env.retry_count[idx])
        ),
    )


def random_grasp_policy(env):
    return env.action_space.sample()


def fixed_center_close_grasp_policy(env):
    action = np.zeros(5, dtype=np.float32)
    action[4] = 0.82
    return action


def heuristic_alignment_grasp_policy(env):
    action = np.zeros(5, dtype=np.float32)
    action[0] = np.clip(float(env.offset_xyz[0]), -0.02, 0.02)
    action[1] = np.clip(float(env.offset_xyz[1]), -0.02, 0.02)
    action[2] = np.clip(float(env.offset_xyz[2]), -0.01, 0.01)
    action[3] = np.clip(float(env.yaw_error), -0.35, 0.35)
    action[4] = 0.82
    return action

