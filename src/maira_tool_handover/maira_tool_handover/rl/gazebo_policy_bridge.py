from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from maira_tool_handover.rl.rl_config import POLICY_DIR


@dataclass
class GazeboPolicySelection:
    episode_mode: str
    ordering_policy: str
    grasp_policy: str
    ordering_checkpoint: str | None
    grasp_checkpoint: str | None
    multi_object_ready: bool
    notes: list[str]


def _checkpoint_if_exists(name: str) -> str | None:
    path = POLICY_DIR / name
    return str(path) if path.exists() else None


def resolve_gazebo_policy_selection(episode_mode: str, ordering_policy: str, grasp_policy: str) -> GazeboPolicySelection:
    notes: list[str] = []
    ordering_checkpoint = None
    grasp_checkpoint = None

    if ordering_policy == "ordering_rl_best":
        # No dedicated best ordering checkpoint is produced yet.
        ordering_checkpoint = _checkpoint_if_exists("ordering_ppo_latest.zip")
        notes.append("ordering_rl_best mapped to ordering_ppo_latest.zip because no separate best checkpoint exists.")
    elif ordering_policy == "ordering_rl_latest":
        ordering_checkpoint = _checkpoint_if_exists("ordering_ppo_latest.zip")

    if grasp_policy == "grasp_rl_best":
        grasp_checkpoint = _checkpoint_if_exists("grasp_sac_best.zip") or _checkpoint_if_exists("grasp_sac_latest.zip")
        notes.append("grasp_rl_best prefers grasp_sac_best.zip and falls back to grasp_sac_latest.zip.")
    elif grasp_policy == "grasp_rl_latest":
        grasp_checkpoint = _checkpoint_if_exists("grasp_sac_latest.zip")

    if episode_mode == "motion_only_gazebo":
        notes.append("motion_only_gazebo currently executes the clean one-object motion sequence only.")
        notes.append("Ordering policy does not yet change a multi-object Gazebo task order.")
        notes.append("Grasp policy can only serve as metadata or future pose-offset input in motion-only mode.")

    if episode_mode == "physics_grasp_gazebo":
        notes.append("physics_grasp_gazebo is not implemented in the epoch runner yet.")

    return GazeboPolicySelection(
        episode_mode=episode_mode,
        ordering_policy=ordering_policy,
        grasp_policy=grasp_policy,
        ordering_checkpoint=ordering_checkpoint,
        grasp_checkpoint=grasp_checkpoint,
        multi_object_ready=False,
        notes=notes,
    )
