from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from maira_tool_handover.rl.gazebo_rl_env import HOME_READY_POSE


GRASP_ACTION_LOW = np.asarray([-0.02, -0.02, -0.01, -0.35, 0.25], dtype=np.float32)
GRASP_ACTION_HIGH = np.asarray([0.02, 0.02, 0.01, 0.35, 1.0], dtype=np.float32)

PREFERRED_CLOSE_BY_CLASS = {
    "hammer": 0.90,
    "screwdriver": 0.78,
    "wrench": 0.86,
    "plier": 0.82,
    "screw": 0.76,
}


def _tool_distance_to_home(tool: dict[str, Any]) -> float:
    pos = np.asarray(tool["position"], dtype=np.float32)
    return float(np.linalg.norm(pos - HOME_READY_POSE))


def _available_tools(tools: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    return [(index, tool) for index, tool in enumerate(tools) if tool.get("available", False)]


def choose_heuristic_ordering(
    tools: list[dict[str, Any]],
    requested_tool_class: str | None,
) -> dict[str, Any]:
    available = _available_tools(tools)
    requested_matches = [
        (index, tool) for index, tool in available if tool.get("class") == requested_tool_class
    ]
    pool = requested_matches if requested_matches else available
    no_exact_match = not requested_matches
    if not pool:
        return {
            "selected_index": 0,
            "selected_tool": None,
            "decision_time_s": 0.0,
            "cost": None,
            "cost_components": None,
            "no_exact_match": True,
            "rule": "no_available_tools",
        }
    ranked = sorted(
        pool,
        key=lambda item: (
            float(item[1].get("risk", 0.0)),
            float(item[1].get("difficulty", 0.0)),
            _tool_distance_to_home(item[1]),
            int(item[0]),
        ),
    )
    selected_index, selected_tool = ranked[0]
    return {
        "selected_index": int(selected_index),
        "selected_tool": selected_tool,
        "decision_time_s": 0.0,
        "cost": None,
        "cost_components": {
            "risk": float(selected_tool.get("risk", 0.0)),
            "difficulty": float(selected_tool.get("difficulty", 0.0)),
            "distance_to_home": _tool_distance_to_home(selected_tool),
            "stable_index": int(selected_index),
        },
        "no_exact_match": no_exact_match,
        "rule": "requested_class_then_risk_then_difficulty_then_distance_then_index",
    }


def greedy_ordering_cost(
    tool: dict[str, Any],
    *,
    requested_tool_class: str | None,
    stable_index: int,
    exact_match_exists: bool,
) -> dict[str, float]:
    distance = _tool_distance_to_home(tool)
    risk = float(tool.get("risk", 0.0))
    difficulty = float(tool.get("difficulty", 0.0))
    wrong_class_penalty = (
        100.0 if exact_match_exists and tool.get("class") != requested_tool_class else 0.0
    )
    cost = (
        1.0 * distance
        + 0.75 * risk
        + 0.55 * difficulty
        + 0.01 * float(stable_index)
        + wrong_class_penalty
    )
    return {
        "distance": distance,
        "risk": risk,
        "difficulty": difficulty,
        "stable_index": float(stable_index),
        "wrong_class_penalty": wrong_class_penalty,
        "total": float(cost),
    }


def choose_greedy_ordering(
    tools: list[dict[str, Any]],
    requested_tool_class: str | None,
) -> dict[str, Any]:
    available = _available_tools(tools)
    exact_match_exists = any(tool.get("class") == requested_tool_class for _, tool in available)
    if not available:
        return {
            "selected_index": 0,
            "selected_tool": None,
            "decision_time_s": 0.0,
            "cost": None,
            "cost_components": None,
            "no_exact_match": True,
            "rule": "no_available_tools",
        }
    scored = []
    for index, tool in available:
        components = greedy_ordering_cost(
            tool,
            requested_tool_class=requested_tool_class,
            stable_index=index,
            exact_match_exists=exact_match_exists,
        )
        scored.append((components["total"], index, tool, components))
    scored.sort(key=lambda item: (item[0], item[1]))
    total_cost, selected_index, selected_tool, components = scored[0]
    return {
        "selected_index": int(selected_index),
        "selected_tool": selected_tool,
        "decision_time_s": 0.0,
        "cost": float(total_cost),
        "cost_components": components,
        "no_exact_match": not exact_match_exists,
        "rule": "requested_class_constrained_weighted_immediate_cost",
    }


def heuristic_grasp_action(selected_tool: dict[str, Any]) -> dict[str, Any]:
    tool_class = selected_tool.get("class")
    close_fraction = float(PREFERRED_CLOSE_BY_CLASS.get(tool_class, 0.82))
    action = np.asarray([0.0, 0.0, 0.0, 0.0, close_fraction], dtype=np.float32)
    return {
        "action": action.tolist(),
        "candidates_evaluated": 1,
        "cost": 0.0,
        "cost_components": {
            "distance_from_center": 0.0,
            "yaw_misalignment": 0.0,
            "boundary_penalty": 0.0,
            "risk_penalty": float(selected_tool.get("risk", 0.0)),
            "close_fraction_penalty": abs(close_fraction - 0.82),
        },
        "rule": "centered_tool_pose_with_fixed_close_fraction",
    }


def _grasp_workspace_penalty(tool: dict[str, Any], dx: float, dy: float, dz: float) -> float:
    x, y, z = [float(v) for v in tool["position"]]
    final_x = x + dx
    final_y = y + dy
    final_z = z + dz
    if final_x < 0.50 or final_x > 0.82:
        return 100.0
    if final_y < -0.18 or final_y > 0.16:
        return 100.0
    if final_z < 0.33 or final_z > 0.45:
        return 100.0
    return 0.0


def greedy_grasp_action(selected_tool: dict[str, Any]) -> dict[str, Any]:
    tool_class = selected_tool.get("class")
    preferred_close = float(PREFERRED_CLOSE_BY_CLASS.get(tool_class, 0.82))
    yaw_candidates = (-0.12, 0.0, 0.12)
    dx_candidates = (-0.005, 0.0, 0.005)
    dy_candidates = (-0.005, 0.0, 0.005)
    dz_candidates = (-0.002, 0.0, 0.002)
    close_candidates = tuple(
        sorted(
            {
                max(float(GRASP_ACTION_LOW[4]), min(float(GRASP_ACTION_HIGH[4]), preferred_close - 0.06)),
                max(float(GRASP_ACTION_LOW[4]), min(float(GRASP_ACTION_HIGH[4]), preferred_close)),
                max(float(GRASP_ACTION_LOW[4]), min(float(GRASP_ACTION_HIGH[4]), preferred_close + 0.06)),
            }
        )
    )
    best: tuple[float, list[float], dict[str, float]] | None = None
    for dx, dy, dz, dyaw, close_fraction in itertools.product(
        dx_candidates, dy_candidates, dz_candidates, yaw_candidates, close_candidates
    ):
        offset_mag = math.sqrt(dx * dx + dy * dy + dz * dz)
        yaw_mag = abs(dyaw)
        boundary_penalty = _grasp_workspace_penalty(selected_tool, dx, dy, dz)
        close_fraction_penalty = abs(close_fraction - preferred_close)
        risk_penalty = float(selected_tool.get("risk", 0.0))
        difficulty_penalty = float(selected_tool.get("difficulty", 0.0))
        total = (
            25.0 * offset_mag
            + 4.0 * yaw_mag
            + 2.0 * close_fraction_penalty
            + 3.0 * risk_penalty
            + 2.0 * difficulty_penalty
            + boundary_penalty
        )
        components = {
            "distance_from_center": float(offset_mag),
            "yaw_misalignment": float(yaw_mag),
            "boundary_penalty": float(boundary_penalty),
            "risk_penalty": float(risk_penalty),
            "difficulty_penalty": float(difficulty_penalty),
            "close_fraction_penalty": float(close_fraction_penalty),
            "total": float(total),
        }
        action = [float(dx), float(dy), float(dz), float(dyaw), float(close_fraction)]
        if best is None or total < best[0]:
            best = (float(total), action, components)
    assert best is not None
    return {
        "action": best[1],
        "candidates_evaluated": len(dx_candidates) * len(dy_candidates) * len(dz_candidates) * len(yaw_candidates) * len(close_candidates),
        "cost": best[0],
        "cost_components": best[2],
        "rule": "bounded_candidate_search_on_immediate_alignment_cost",
    }


def action_within_bounds(action: list[float]) -> bool:
    arr = np.asarray(action, dtype=np.float32)
    return bool(np.all(arr >= GRASP_ACTION_LOW - 1e-6) and np.all(arr <= GRASP_ACTION_HIGH + 1e-6))
