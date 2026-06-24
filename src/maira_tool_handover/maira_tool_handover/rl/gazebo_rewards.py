from __future__ import annotations

from typing import Any


def _safe_div(value: float | None, denom: float) -> float:
    if value is None:
        return 0.0
    return float(value) / float(denom)


def compute_ordering_reward_details(
    selected_tool: dict[str, Any] | None,
    requested_tool_class: str | None,
    execution_success: bool,
    metrics: dict[str, Any] | None,
    retry_count: int = 0,
) -> dict[str, float | bool | str | None]:
    metrics = metrics or {}
    if selected_tool is None:
        return {
            "total": -100.0,
            "correct_selection": False,
            "requested_tool_class": requested_tool_class,
            "selected_tool_class": None,
            "selection_reward": -80.0,
            "motion_reward": -20.0,
            "risk_bonus": 0.0,
            "difficulty_bonus": 0.0,
            "joint_cost_penalty": 0.0,
            "makespan_penalty": 0.0,
            "path_length_penalty": 0.0,
            "retry_penalty": -float(retry_count),
        }

    selected_class = selected_tool.get("class")
    correct_selection = bool(selected_class == requested_tool_class)
    selection_reward = 80.0 if correct_selection else -80.0
    motion_reward = 20.0 if (execution_success and correct_selection) else 0.0
    if not execution_success:
        motion_reward -= 25.0
    elif not correct_selection:
        motion_reward -= 10.0
    risk_bonus = 6.0 * (1.0 - float(selected_tool.get("risk", 0.0))) if correct_selection else 0.0
    difficulty_bonus = 4.0 * (1.0 - float(selected_tool.get("difficulty", 0.0))) if correct_selection else 0.0
    joint_cost_penalty = -1.5 * _safe_div(metrics.get("joint_cost"), 20.0)
    makespan_penalty = -1.0 * _safe_div(metrics.get("makespan"), 120.0)
    path_length_penalty = -1.0 * _safe_div(metrics.get("tcp_path_length"), 2.0) if metrics.get("tcp_path_length") is not None else 0.0
    retry_penalty = -1.0 * float(retry_count)
    total = (
        selection_reward
        + motion_reward
        + risk_bonus
        + difficulty_bonus
        + joint_cost_penalty
        + makespan_penalty
        + path_length_penalty
        + retry_penalty
    )
    return {
        "total": float(total),
        "correct_selection": correct_selection,
        "requested_tool_class": requested_tool_class,
        "selected_tool_class": selected_class,
        "selection_reward": float(selection_reward),
        "motion_reward": float(motion_reward),
        "risk_bonus": float(risk_bonus),
        "difficulty_bonus": float(difficulty_bonus),
        "joint_cost_penalty": float(joint_cost_penalty),
        "makespan_penalty": float(makespan_penalty),
        "path_length_penalty": float(path_length_penalty),
        "retry_penalty": float(retry_penalty),
    }


def compute_ordering_reward(
    selected_tool: dict[str, Any] | None,
    requested_tools: list[str],
    execution_success: bool,
    metrics: dict[str, Any] | None,
    retry_count: int = 0,
) -> float:
    requested_tool_class = requested_tools[0].split("_")[1] if requested_tools else None
    return float(
        compute_ordering_reward_details(
            selected_tool=selected_tool,
            requested_tool_class=requested_tool_class,
            execution_success=execution_success,
            metrics=metrics,
            retry_count=retry_count,
        )["total"]
    )


def compute_grasp_reward_details(
    selected_tool: dict[str, Any] | None,
    execution_success: bool,
    tracking_error_position: float | None,
    grasp_action: list[float],
    retrieval_success_available: bool,
    retrieval_success: bool | None,
    failure_reason: str | None,
    metrics: dict[str, Any] | None,
    gripper_moved_detected: bool | None = None,
    mapped_close_fraction: float | None = None,
    saturation_count: int = 0,
) -> dict[str, float | bool | None]:
    metrics = metrics or {}
    if selected_tool is None:
        return {"total": -50.0}
    reach_reward = 25.0 if execution_success else -20.0
    position_error_reward = 0.0
    yaw_alignment_reward = 0.0
    if tracking_error_position is not None:
        position_error_reward = max(0.0, 12.0 - 300.0 * float(tracking_error_position))
        if float(tracking_error_position) > 0.02:
            position_error_reward -= 15.0
    motion_success_reward = 6.0 if execution_success else 0.0
    gripper_actuation_reward = 4.0 if gripper_moved_detected else (-8.0 if mapped_close_fraction is not None and mapped_close_fraction < 0.25 else 0.0)
    physical_tool_motion_reward = 0.0
    lift_reward = 0.0
    retrieval_reward = 0.0
    if retrieval_success_available:
        retrieval_reward = 50.0 if retrieval_success else -50.0
    action_magnitude_penalty = -6.0 * sum(float(v) * float(v) for v in grasp_action[:4]) ** 0.5
    saturation_penalty = -2.5 * float(saturation_count)
    close_fraction_penalty = -6.0 if mapped_close_fraction is not None and mapped_close_fraction < 0.25 else 0.0
    collision_penalty = 0.0
    planning_failure_penalty = -20.0 if failure_reason in {"planning_failed", "execution_failed"} else 0.0
    timeout_penalty = -20.0 if failure_reason == "timeout" else 0.0
    joint_cost_penalty = -1.2 * _safe_div(metrics.get("joint_cost"), 20.0)
    makespan_penalty = -1.0 * _safe_div(metrics.get("makespan"), 120.0)
    total = (
        reach_reward
        + position_error_reward
        + yaw_alignment_reward
        + motion_success_reward
        + gripper_actuation_reward
        + physical_tool_motion_reward
        + lift_reward
        + retrieval_reward
        + action_magnitude_penalty
        + saturation_penalty
        + close_fraction_penalty
        + collision_penalty
        + planning_failure_penalty
        + timeout_penalty
        + joint_cost_penalty
        + makespan_penalty
    )
    return {
        "total": float(total),
        "reach_reward": float(reach_reward),
        "position_error_reward": float(position_error_reward),
        "yaw_alignment_reward": float(yaw_alignment_reward),
        "motion_success_reward": float(motion_success_reward),
        "gripper_actuation_reward": float(gripper_actuation_reward),
        "physical_tool_motion_reward": float(physical_tool_motion_reward),
        "lift_reward": float(lift_reward),
        "retrieval_reward": float(retrieval_reward),
        "action_magnitude_penalty": float(action_magnitude_penalty),
        "saturation_penalty": float(saturation_penalty),
        "close_fraction_penalty": float(close_fraction_penalty),
        "collision_penalty": float(collision_penalty),
        "planning_failure_penalty": float(planning_failure_penalty),
        "timeout_penalty": float(timeout_penalty),
        "joint_cost_penalty": float(joint_cost_penalty),
        "makespan_penalty": float(makespan_penalty),
    }


def compute_grasp_reward(
    selected_tool: dict[str, Any] | None,
    execution_success: bool,
    tracking_error_position: float | None,
    grasp_action: list[float],
    retrieval_success_available: bool,
    retrieval_success: bool | None,
    failure_reason: str | None,
    metrics: dict[str, Any] | None,
) -> float:
    return float(
        compute_grasp_reward_details(
            selected_tool=selected_tool,
            execution_success=execution_success,
            tracking_error_position=tracking_error_position,
            grasp_action=grasp_action,
            retrieval_success_available=retrieval_success_available,
            retrieval_success=retrieval_success,
            failure_reason=failure_reason,
            metrics=metrics,
        )["total"]
    )
