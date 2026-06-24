from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from maira_tool_handover.rl.gazebo_online_policies import GraspRLAgent, OrderingRLAgent


@dataclass
class GazeboControlDecision:
    ordering_action_index: int
    selected_tool_name: str | None
    ordering_log_prob: float
    ordering_diagnostics: dict[str, Any]
    grasp_action: list[float]
    grasp_log_prob: float
    grasp_diagnostics: dict[str, Any]
    used_ordering_rl: bool
    used_grasp_rl: bool


class GazeboRLControlLayer:
    def __init__(
        self,
        ordering_policy_name: str,
        grasp_policy_name: str,
        ordering_agent: OrderingRLAgent | None,
        grasp_agent: GraspRLAgent | None,
    ) -> None:
        self.ordering_policy_name = ordering_policy_name
        self.grasp_policy_name = grasp_policy_name
        self.ordering_agent = ordering_agent
        self.grasp_agent = grasp_agent

    def choose_ordering(self, ordering_observation: np.ndarray, action_mask: np.ndarray, tools: list[dict[str, Any]]):
        used_ordering_rl = self.ordering_policy_name.startswith("ordering_rl")
        if used_ordering_rl:
            if self.ordering_agent is None:
                raise RuntimeError("ordering RL policy requested but no ordering agent is loaded")
            selection = self.ordering_agent.select_action(ordering_observation, action_mask, deterministic=False)
            selected_tool = tools[selection.action] if 0 <= selection.action < len(tools) else None
        else:
            valid_indices = np.flatnonzero(action_mask > 0.5)
            selection_action = int(valid_indices[0]) if valid_indices.size else 0
            selection = type("Selection", (), {"action": selection_action, "log_prob": 0.0})
            selected_tool = tools[selection_action] if 0 <= selection_action < len(tools) else None
        if used_ordering_rl and len(tools) > 1 and selected_tool is None:
            raise RuntimeError("ordering_policy is RL but selected_tool_name is not coming from model output")
        return selection, selected_tool, used_ordering_rl

    def choose_grasp(self, grasp_observation: np.ndarray):
        used_grasp_rl = self.grasp_policy_name.startswith("grasp_rl")
        if used_grasp_rl:
            if self.grasp_agent is None:
                raise RuntimeError("grasp RL policy requested but no grasp agent is loaded")
            grasp_selection = self.grasp_agent.select_action(grasp_observation, deterministic=False)
        else:
            grasp_selection = type("Selection", (), {"action": [0.0, 0.0, 0.0, 0.0, 0.82], "log_prob": 0.0})
        if used_grasp_rl and grasp_selection.action == [0.0, 0.0, 0.0, 0.0, 0.82]:
            raise RuntimeError("grasp_policy is RL but grasp correction fell back to a fixed heuristic")
        return grasp_selection, used_grasp_rl

    def choose(self, ordering_observation: np.ndarray, action_mask: np.ndarray, grasp_observation: np.ndarray, tools: list[dict[str, Any]]) -> GazeboControlDecision:
        selection, selected_tool, used_ordering_rl = self.choose_ordering(
            ordering_observation, action_mask, tools
        )
        grasp_selection, used_grasp_rl = self.choose_grasp(grasp_observation)
        return GazeboControlDecision(
            ordering_action_index=int(selection.action),
            selected_tool_name=selected_tool["name"] if selected_tool else None,
            ordering_log_prob=float(selection.log_prob),
            ordering_diagnostics=dict(getattr(selection, "diagnostics", {}) or {}),
            grasp_action=[float(v) for v in grasp_selection.action],
            grasp_log_prob=float(grasp_selection.log_prob),
            grasp_diagnostics=dict(getattr(grasp_selection, "diagnostics", {}) or {}),
            used_ordering_rl=used_ordering_rl,
            used_grasp_rl=used_grasp_rl,
        )
