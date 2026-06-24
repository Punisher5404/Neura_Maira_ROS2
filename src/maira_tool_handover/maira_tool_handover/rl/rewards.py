from __future__ import annotations

from maira_tool_handover.rl.rl_config import l2_norm


def compute_grasp_reward(
    *,
    between_prongs: bool,
    contact: bool,
    mini_lift_success: bool,
    stable_after_lift: bool,
    fell: bool,
    jumped: bool,
    correction_xyzdyaw,
    gripper_close: float,
) -> float:
    reward = 0.0
    if mini_lift_success:
        reward += 10.0
    if between_prongs:
        reward += 5.0
    if contact:
        reward += 3.0
    if stable_after_lift:
        reward += 2.0
    if fell:
        reward -= 10.0
    if jumped:
        reward -= 8.0
    if not contact:
        reward -= 5.0
    reward -= l2_norm(correction_xyzdyaw)
    reward -= max(0.0, float(gripper_close) - 1.0) * 0.5
    return reward


def compute_ordering_reward(
    *,
    retrieval_success: bool,
    completed_all: bool,
    dropped: bool,
    blocked: bool,
    step_cost: float,
    travel_distance: float,
    unnecessary_retry: bool,
    fixed_order_violation: bool,
) -> float:
    reward = -1.0 * step_cost
    reward -= 0.5 * travel_distance
    if retrieval_success:
        reward += 20.0
    if completed_all:
        reward += 50.0
    if not retrieval_success:
        reward -= 10.0
    if dropped:
        reward -= 20.0
    if blocked:
        reward -= 5.0
    if unnecessary_retry:
        reward -= 5.0
    if fixed_order_violation:
        reward -= 25.0
    return reward

