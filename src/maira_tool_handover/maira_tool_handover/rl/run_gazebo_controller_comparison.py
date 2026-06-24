from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from maira_tool_handover.rl.controller_baselines import (
    action_within_bounds,
    choose_greedy_ordering,
    choose_heuristic_ordering,
    greedy_grasp_action,
    heuristic_grasp_action,
)
from maira_tool_handover.rl.evaluation_metrics import markdown_table, write_summary_json
from maira_tool_handover.rl.gazebo_online_policies import GraspRLAgent, OrderingRLAgent
from maira_tool_handover.rl.gazebo_reset_manager import cleanup_stale_processes
from maira_tool_handover.rl.gazebo_rl_env import GazeboRLEnv, GazeboRLEnvConfig
from maira_tool_handover.rl.rl_config import LOG_DIR, POLICY_DIR, save_json


COMPARISON_ROOT = LOG_DIR / "controller_comparison"
DEFAULT_ORDERING_PREFIX = "gazebo_ordering_v2"
DEFAULT_GRASP_PREFIX = "gazebo_grasp_sac"
DEFAULT_SEEDS = [701, 702, 703, 704, 705, 706, 707, 708, 709, 710]
ENVIRONMENT_STATE_PATH = POLICY_DIR / "gazebo_environment_training_state.json"
LEGACY_ORDERING_STATE_PATH = POLICY_DIR / "gazebo_ordering_v2_training_state.json"
LEGACY_GRASP_STATE_PATH = POLICY_DIR / "gazebo_grasp_training_state.json"
CURRENT_PROGRESS_PATH = LOG_DIR / "gazebo_online_rl" / "current_training_progress.json"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--ordering-checkpoint-prefix", type=str, default=DEFAULT_ORDERING_PREFIX)
    parser.add_argument("--grasp-checkpoint-prefix", type=str, default=DEFAULT_GRASP_PREFIX)
    parser.add_argument("--ordering-controller", choices=["rl", "heuristic", "greedy"], default=None)
    parser.add_argument("--grasp-controller", choices=["rl", "heuristic", "greedy"], default=None)
    parser.add_argument("--evaluation-seeds", type=str, default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--comparison-dir", type=str, default="")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--timeout-sec", type=int, default=300)
    parser.add_argument("--reset-mode", choices=["relaunch"], default="relaunch")
    parser.add_argument("--training-motion-mode", choices=["full"], default="full")
    parser.add_argument("--num-tools", type=int, default=4)
    parser.add_argument("--tool-classes", type=str, default="hammer,screwdriver,wrench,plier")
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_for(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_seeds(seed_text: str, expected_episodes: int) -> list[int]:
    seeds = [int(item.strip()) for item in seed_text.split(",") if item.strip()]
    if len(seeds) != expected_episodes:
        raise SystemExit(
            f"--evaluation-seeds count ({len(seeds)}) must equal --episodes ({expected_episodes})"
        )
    return seeds


def current_counters() -> dict[str, int]:
    ordering_state = _load_json(LEGACY_ORDERING_STATE_PATH)
    grasp_state = _load_json(LEGACY_GRASP_STATE_PATH)
    env_state = _load_json(ENVIRONMENT_STATE_PATH)
    return {
        "global_environment_episode_index": int(env_state.get("global_environment_episode_index", 0)),
        "ordering_training_episode_count": int(ordering_state.get("training_episode_count", 0)),
        "grasp_training_episode_count": int(grasp_state.get("training_episode_count", 0)),
    }


def fingerprint_paths(ordering_prefix: str, grasp_prefix: str) -> dict[str, dict[str, Any]]:
    paths = {
        "ordering_latest": POLICY_DIR / f"{ordering_prefix}_latest.zip",
        "ordering_best": POLICY_DIR / f"{ordering_prefix}_best.zip",
        "ordering_state": POLICY_DIR / f"{ordering_prefix}_training_state.json",
        "grasp_latest": POLICY_DIR / f"{grasp_prefix}_latest.zip",
        "grasp_best": POLICY_DIR / f"{grasp_prefix}_best.zip",
        "grasp_state": POLICY_DIR / f"{grasp_prefix}_training_state.json",
        "environment_state": ENVIRONMENT_STATE_PATH,
        "current_progress": CURRENT_PROGRESS_PATH,
    }
    snapshot: dict[str, dict[str, Any]] = {}
    for key, path in paths.items():
        snapshot[key] = {
            "path": str(path),
            "exists": path.is_file(),
            "size": path.stat().st_size if path.is_file() else None,
            "mtime_ns": path.stat().st_mtime_ns if path.is_file() else None,
            "sha256": sha256_for(path),
        }
    snapshot["counters"] = current_counters()
    return snapshot


def verify_fingerprints_unchanged(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    unchanged = True
    details = {}
    for key, before_value in before.items():
        if key == "counters":
            same = before_value == after.get(key)
        else:
            same = before_value == after.get(key)
        details[key] = {"before": before_value, "after": after.get(key), "unchanged": same}
        unchanged = unchanged and same
    return {"unchanged": unchanged, "details": details}


def controller_specifications(args) -> list[dict[str, str]]:
    if (args.ordering_controller is None) != (args.grasp_controller is None):
        raise SystemExit("Provide both --ordering-controller and --grasp-controller or neither")
    if args.ordering_controller and args.grasp_controller:
        label = (
            args.ordering_controller
            if args.ordering_controller == args.grasp_controller
            else f"{args.ordering_controller}_{args.grasp_controller}"
        )
        return [
            {
                "label": label,
                "ordering_controller": args.ordering_controller,
                "grasp_controller": args.grasp_controller,
            }
        ]
    return [
        {"label": "rl", "ordering_controller": "rl", "grasp_controller": "rl"},
        {"label": "heuristic", "ordering_controller": "heuristic", "grasp_controller": "heuristic"},
        {"label": "greedy", "ordering_controller": "greedy", "grasp_controller": "greedy"},
    ]


def comparison_dir(args) -> Path:
    if args.comparison_dir:
        return Path(args.comparison_dir)
    return COMPARISON_ROOT / f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def make_env(args, tool_classes: list[str]) -> GazeboRLEnv:
    return GazeboRLEnv(
        GazeboRLEnvConfig(
            headless=args.headless,
            gui_final=False,
            post_episode_hold_sec=0,
            timeout_sec=args.timeout_sec,
            reset_mode=args.reset_mode,
            num_tools=args.num_tools,
            tool_classes=tool_classes,
            seed=0,
            training_motion_mode=args.training_motion_mode,
        )
    )


def load_ordering_agent(prefix: str) -> OrderingRLAgent:
    return OrderingRLAgent.load(POLICY_DIR / f"{prefix}_latest.zip")


def load_grasp_agent(prefix: str) -> GraspRLAgent:
    return GraspRLAgent.load(POLICY_DIR / f"{prefix}_latest.zip")


def choose_ordering_action(
    *,
    controller: str,
    ordering_prefix: str,
    ordering_observation: np.ndarray,
    action_mask: np.ndarray,
    tools: list[dict[str, Any]],
    requested_tool_class: str | None,
) -> dict[str, Any]:
    started = time.monotonic()
    if controller == "rl":
        agent = load_ordering_agent(ordering_prefix)
        selection = agent.select_action(ordering_observation, action_mask, deterministic=True)
        selected_index = int(selection.action)
        selected_tool = tools[selected_index] if 0 <= selected_index < len(tools) else None
        return {
            "ordering_action": selected_index,
            "selected_tool": selected_tool,
            "selected_tool_name": selected_tool["name"] if selected_tool else None,
            "selected_tool_class": selected_tool.get("class") if selected_tool else None,
            "decision_time_s": time.monotonic() - started,
            "ordering_logits": selection.diagnostics.get("logits"),
            "ordering_probabilities": selection.diagnostics.get("probabilities"),
            "ordering_entropy": selection.diagnostics.get("entropy"),
            "cost": None,
            "cost_components": None,
            "rule": "deterministic_checkpoint_argmax",
        }
    if controller == "heuristic":
        result = choose_heuristic_ordering(tools, requested_tool_class)
    elif controller == "greedy":
        result = choose_greedy_ordering(tools, requested_tool_class)
    else:
        raise RuntimeError(f"Unsupported ordering controller: {controller}")
    result["decision_time_s"] = time.monotonic() - started
    result["ordering_action"] = int(result["selected_index"])
    result["selected_tool_name"] = result["selected_tool"]["name"] if result.get("selected_tool") else None
    result["selected_tool_class"] = result["selected_tool"].get("class") if result.get("selected_tool") else None
    result["ordering_logits"] = None
    result["ordering_probabilities"] = None
    result["ordering_entropy"] = None
    return result


def choose_grasp_action(
    *,
    controller: str,
    grasp_prefix: str,
    env: GazeboRLEnv,
    selected_tool: dict[str, Any],
) -> dict[str, Any]:
    started = time.monotonic()
    if controller == "rl":
        agent = load_grasp_agent(grasp_prefix)
        grasp_observation = env.build_grasp_observation(selected_tool)
        selection = agent.select_action(grasp_observation, deterministic=True)
        return {
            "grasp_observation": grasp_observation.tolist(),
            "grasp_action": [float(v) for v in selection.action],
            "raw_grasp_action": selection.diagnostics.get("raw_action"),
            "bounded_grasp_action": selection.diagnostics.get("bounded_action"),
            "action_mean": selection.diagnostics.get("action_mean"),
            "action_std": selection.diagnostics.get("action_std"),
            "action_saturation_flags": selection.diagnostics.get("action_saturation_flags"),
            "mapped_close_fraction": selection.diagnostics.get("mapped_close_fraction"),
            "decision_time_s": time.monotonic() - started,
            "cost": None,
            "cost_components": None,
            "rule": "deterministic_checkpoint_mean_action",
        }
    if controller == "heuristic":
        baseline = heuristic_grasp_action(selected_tool)
    elif controller == "greedy":
        baseline = greedy_grasp_action(selected_tool)
    else:
        raise RuntimeError(f"Unsupported grasp controller: {controller}")
    grasp_observation = env.build_grasp_observation(selected_tool)
    return {
        "grasp_observation": grasp_observation.tolist(),
        "grasp_action": [float(v) for v in baseline["action"]],
        "raw_grasp_action": None,
        "bounded_grasp_action": [float(v) for v in baseline["action"]],
        "action_mean": None,
        "action_std": None,
        "action_saturation_flags": None,
        "mapped_close_fraction": float(baseline["action"][4]),
        "decision_time_s": time.monotonic() - started,
        "cost": baseline["cost"],
        "cost_components": baseline["cost_components"],
        "rule": baseline["rule"],
        "candidates_evaluated": baseline["candidates_evaluated"],
    }


def metrics_row(label: str, episode: dict[str, Any]) -> dict[str, Any]:
    metrics = episode.get("metrics") or {}
    tracking = metrics.get("tracking_error") or {}
    return {
        "controller_label": label,
        "seed": episode["seed"],
        "requested_tool_class": episode["requested_tool_class"],
        "selected_tool_class": episode["selected_tool_class"],
        "correct_selection": episode["correct_selection"],
        "execution_success": episode["execution_success"],
        "reward_ordering": episode["reward_ordering"],
        "reward_grasp": episode["reward_grasp"],
        "reward_total": float(episode["reward_ordering"]) + float(episode["reward_grasp"]),
        "joint_cost": metrics.get("joint_cost"),
        "makespan": metrics.get("makespan"),
        "tracking_error_m": tracking.get("final_position_error_m"),
        "planning_time_s": episode["motion_planning_time_s"],
        "execution_time_s": episode["motion_execution_time_s"],
        "scene_time_s": episode["total_scene_time_s"],
        "close_fraction": episode["close_fraction"],
        "failure_reason": episode.get("failure_reason"),
        "infrastructure_failure": episode.get("infrastructure_failure"),
    }


def summarize_controller(label: str, ordering_controller: str, grasp_controller: str, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    rewards_total = [float(ep["reward_ordering"]) + float(ep["reward_grasp"]) for ep in episodes]
    rewards_ordering = [float(ep["reward_ordering"]) for ep in episodes]
    rewards_grasp = [float(ep["reward_grasp"]) for ep in episodes]
    planning_times = [float(ep["motion_planning_time_s"]) for ep in episodes if ep["motion_planning_time_s"] is not None]
    execution_times = [float(ep["motion_execution_time_s"]) for ep in episodes if ep["motion_execution_time_s"] is not None]
    scene_times = [float(ep["total_scene_time_s"]) for ep in episodes]
    close_fractions = [float(ep["close_fraction"]) for ep in episodes if ep["close_fraction"] is not None]
    action_bound_violations = sum(1 for ep in episodes if not ep["action_bounds_valid"])
    infra_failures = sum(1 for ep in episodes if ep.get("infrastructure_failure"))
    summary = {
        "controller_label": label,
        "ordering_controller": ordering_controller,
        "grasp_controller": grasp_controller,
        "scene_count": len(episodes),
        "ordering_accuracy_count": sum(1 for ep in episodes if ep["correct_selection"]),
        "execution_success_count": sum(1 for ep in episodes if ep["execution_success"]),
        "ordering_accuracy": sum(1 for ep in episodes if ep["correct_selection"]) / len(episodes) if episodes else 0.0,
        "execution_success_rate": sum(1 for ep in episodes if ep["execution_success"]) / len(episodes) if episodes else 0.0,
        "average_total_reward": float(statistics.fmean(rewards_total)) if rewards_total else 0.0,
        "average_ordering_reward": float(statistics.fmean(rewards_ordering)) if rewards_ordering else 0.0,
        "average_grasp_reward": float(statistics.fmean(rewards_grasp)) if rewards_grasp else 0.0,
        "average_planning_time_s": float(statistics.fmean(planning_times)) if planning_times else None,
        "average_execution_time_s": float(statistics.fmean(execution_times)) if execution_times else None,
        "average_total_scene_time_s": float(statistics.fmean(scene_times)) if scene_times else None,
        "median_total_scene_time_s": float(statistics.median(scene_times)) if scene_times else None,
        "infrastructure_failure_count": infra_failures,
        "infrastructure_failure_rate": infra_failures / len(episodes) if episodes else 0.0,
        "average_close_fraction": float(statistics.fmean(close_fractions)) if close_fractions else None,
        "action_bound_violations": action_bound_violations,
        "per_requested_class": {},
    }
    for tool_class in sorted({ep["requested_tool_class"] for ep in episodes}):
        group = [ep for ep in episodes if ep["requested_tool_class"] == tool_class]
        summary["per_requested_class"][tool_class] = {
            "scene_count": len(group),
            "ordering_accuracy_count": sum(1 for ep in group if ep["correct_selection"]),
            "execution_success_count": sum(1 for ep in group if ep["execution_success"]),
            "ordering_accuracy": sum(1 for ep in group if ep["correct_selection"]) / len(group) if group else 0.0,
            "execution_success_rate": sum(1 for ep in group if ep["execution_success"]) / len(group) if group else 0.0,
            "average_grasp_reward": float(statistics.fmean(float(ep["reward_grasp"]) for ep in group)) if group else 0.0,
            "average_planning_time_s": float(statistics.fmean(float(ep["motion_planning_time_s"]) for ep in group if ep["motion_planning_time_s"] is not None)) if group else None,
            "failure_reasons": sorted({str(ep.get("failure_reason")) for ep in group if ep.get("failure_reason")}),
        }
    return summary


def _orphan_process_snapshot() -> str:
    completed = subprocess.run(
        ["bash", "-lc", "ps -eo pid,etime,cmd | grep -E 'gz sim|ros2 launch|maira_tool_handover.rl.run_gazebo' | grep -v grep || true"],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip()


def run_controller_eval(
    *,
    args,
    label: str,
    ordering_controller: str,
    grasp_controller: str,
    seeds: list[int],
    ordering_prefix: str,
    grasp_prefix: str,
    comparison_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tool_classes = [item.strip() for item in args.tool_classes.split(",") if item.strip()]
    env = make_env(args, tool_classes)
    output_dir = comparison_root / label
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes: list[dict[str, Any]] = []
    try:
        for run_index, seed in enumerate(seeds, start=1):
            scene_started = time.monotonic()
            state = env.reset(seed=seed)
            ordering_obs = np.asarray(state["ordering_observation"], dtype=np.float32)
            action_mask = np.asarray(state["ordering_action_mask"], dtype=np.float32)
            ordering_result = choose_ordering_action(
                controller=ordering_controller,
                ordering_prefix=ordering_prefix,
                ordering_observation=ordering_obs,
                action_mask=action_mask,
                tools=state["tools"],
                requested_tool_class=state["requested_tool_class"],
            )
            selected_tool = ordering_result["selected_tool"]
            if selected_tool is None:
                raise RuntimeError(f"{label}: no selected tool for seed {seed}")
            grasp_result = choose_grasp_action(
                controller=grasp_controller,
                grasp_prefix=grasp_prefix,
                env=env,
                selected_tool=selected_tool,
            )
            _info, _reward, _terminated, _truncated, step_info = env.step(
                ordering_action=int(ordering_result["ordering_action"]),
                grasp_action=[float(v) for v in grasp_result["grasp_action"]],
            )
            motion_bridge = step_info.get("motion_bridge") or {}
            motion_phase = motion_bridge.get("phase_timings") or {}
            episode = {
                "controller_label": label,
                "ordering_controller": ordering_controller,
                "grasp_controller": grasp_controller,
                "run_episode_index": run_index,
                "seed": seed,
                "spawned_tool_names": [tool["name"] for tool in state["tools"]],
                "spawned_tool_classes": [tool["class"] for tool in state["tools"]],
                "spawned_tool_poses": [
                    {
                        "name": tool["name"],
                        "class": tool["class"],
                        "position": tool["position"],
                        "orientation": tool["orientation"],
                        "difficulty": tool.get("difficulty"),
                        "risk": tool.get("risk"),
                        "real_pose_available": tool.get("real_pose_available"),
                    }
                    for tool in state["tools"]
                ],
                "requested_tool_name": state["requested_tools"][0] if state["requested_tools"] else None,
                "requested_tool_class": state["requested_tool_class"],
                "requested_tool_index": state.get("requested_tool_index"),
                "class_mapping": state.get("class_mapping"),
                "ordering_action": int(ordering_result["ordering_action"]),
                "selected_tool_name": ordering_result["selected_tool_name"],
                "selected_tool_class": ordering_result["selected_tool_class"],
                "selected_tool_index": state.get("class_mapping", {}).get(ordering_result["selected_tool_class"]),
                "correct_selection": bool(step_info.get("correct_selection")),
                "ordering_decision_time_s": ordering_result["decision_time_s"],
                "ordering_logits": ordering_result.get("ordering_logits"),
                "ordering_probabilities": ordering_result.get("ordering_probabilities"),
                "ordering_entropy": ordering_result.get("ordering_entropy"),
                "ordering_cost": ordering_result.get("cost"),
                "ordering_cost_components": ordering_result.get("cost_components"),
                "ordering_rule": ordering_result.get("rule"),
                "grasp_observation": grasp_result["grasp_observation"],
                "grasp_action": grasp_result["grasp_action"],
                "dx": float(grasp_result["grasp_action"][0]),
                "dy": float(grasp_result["grasp_action"][1]),
                "dz": float(grasp_result["grasp_action"][2]),
                "yaw_correction": float(grasp_result["grasp_action"][3]),
                "close_fraction": float(grasp_result["grasp_action"][4]),
                "action_bounds_valid": action_within_bounds(grasp_result["grasp_action"]),
                "raw_grasp_action": grasp_result.get("raw_grasp_action"),
                "bounded_grasp_action": grasp_result.get("bounded_grasp_action"),
                "action_mean": grasp_result.get("action_mean"),
                "action_std": grasp_result.get("action_std"),
                "action_saturation_flags": grasp_result.get("action_saturation_flags"),
                "grasp_decision_time_s": grasp_result["decision_time_s"],
                "grasp_cost": grasp_result.get("cost"),
                "grasp_cost_components": grasp_result.get("cost_components"),
                "grasp_rule": grasp_result.get("rule"),
                "final_pickup_pose": step_info.get("final_pickup_pose"),
                "planning_success": step_info.get("execution_success"),
                "execution_success": step_info.get("execution_success"),
                "reach_success": step_info.get("reach_success"),
                "failure_reason": step_info.get("failure_reason"),
                "joint_cost": (step_info.get("metrics") or {}).get("joint_cost"),
                "makespan": (step_info.get("metrics") or {}).get("makespan"),
                "tracking_error": (step_info.get("metrics") or {}).get("tracking_error"),
                "motion_planning_time_s": motion_phase.get("motion_planning_s"),
                "motion_execution_time_s": motion_phase.get("motion_execution_s"),
                "gripper_result": step_info.get("gripper_command_result"),
                "gripper_movement_detected": (step_info.get("gripper_command_result") or {}).get("moved_detected"),
                "final_pose_query_success": step_info.get("final_pose_query_success"),
                "physics_grasp_available": False,
                "grasp_success": step_info.get("grasp_success"),
                "grasp_success_available": step_info.get("grasp_success_available"),
                "retrieval_success_available": step_info.get("retrieval_success_available"),
                "retrieval_success": step_info.get("retrieval_success"),
                "verification_lift_result": None,
                "infrastructure_failure": step_info.get("infrastructure_failure"),
                "timeout": step_info.get("failure_reason") == "timeout",
                "fallback_behavior": "none",
                "orphan_process_check": None,
                "reward_ordering": float(step_info.get("reward_ordering", 0.0)),
                "reward_grasp": float(step_info.get("reward_grasp", 0.0)),
                "ordering_reward_breakdown": step_info.get("ordering_reward_breakdown"),
                "grasp_reward_breakdown": step_info.get("grasp_reward_breakdown"),
                "total_scene_time_s": time.monotonic() - scene_started,
            }
            episode_path = output_dir / f"episode_{run_index:02d}_seed_{seed}.json"
            write_summary_json(episode_path, episode)
            episodes.append(episode)
        summary = summarize_controller(label, ordering_controller, grasp_controller, episodes)
        summary["orphan_process_snapshot_after_run"] = _orphan_process_snapshot()
        write_summary_json(output_dir / "summary.json", summary)
        return episodes, summary
    finally:
        env.close()
        cleanup_stale_processes()


def verify_scene_equivalence(controller_runs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    def _pose_lists_close(reference: list[dict[str, Any]], current: list[dict[str, Any]], tolerance: float = 0.003) -> bool:
        if len(reference) != len(current):
            return False
        for ref_tool, cur_tool in zip(reference, current):
            if ref_tool["name"] != cur_tool["name"] or ref_tool["class"] != cur_tool["class"]:
                return False
            if max(abs(float(a) - float(b)) for a, b in zip(ref_tool["position"], cur_tool["position"])) > tolerance:
                return False
            if max(abs(float(a) - float(b)) for a, b in zip(ref_tool["orientation"], cur_tool["orientation"])) > tolerance:
                return False
        return True

    labels = list(controller_runs.keys())
    reference_label = labels[0]
    reference_by_seed = {episode["seed"]: episode for episode in controller_runs[reference_label]}
    mismatches = []
    for label in labels[1:]:
        by_seed = {episode["seed"]: episode for episode in controller_runs[label]}
        for seed, ref in reference_by_seed.items():
            current = by_seed[seed]
            same = (
                ref["requested_tool_name"] == current["requested_tool_name"]
                and ref["requested_tool_class"] == current["requested_tool_class"]
                and ref["spawned_tool_names"] == current["spawned_tool_names"]
                and ref["spawned_tool_classes"] == current["spawned_tool_classes"]
                and _pose_lists_close(ref["spawned_tool_poses"], current["spawned_tool_poses"])
            )
            if not same:
                mismatches.append({"seed": seed, "reference": reference_label, "label": label})
    return {"scene_equivalent": not mismatches, "mismatches": mismatches}


def paired_rows(controller_runs: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    seeds = [episode["seed"] for episode in controller_runs["rl"]]
    by_label = {label: {episode["seed"]: episode for episode in episodes} for label, episodes in controller_runs.items()}
    rows = []
    for seed in seeds:
        rl_ep = by_label["rl"][seed]
        heuristic_ep = by_label["heuristic"][seed]
        greedy_ep = by_label["greedy"][seed]
        rows.append(
            {
                "seed": seed,
                "requested class": rl_ep["requested_tool_class"],
                "RL selected class": rl_ep["selected_tool_class"],
                "heuristic selected class": heuristic_ep["selected_tool_class"],
                "greedy selected class": greedy_ep["selected_tool_class"],
                "RL execution": rl_ep["execution_success"],
                "heuristic execution": heuristic_ep["execution_success"],
                "greedy execution": greedy_ep["execution_success"],
                "RL scene time": f"{rl_ep['total_scene_time_s']:.2f}",
                "heuristic scene time": f"{heuristic_ep['total_scene_time_s']:.2f}",
                "greedy scene time": f"{greedy_ep['total_scene_time_s']:.2f}",
            }
        )
    return rows


def compare_wins(controller_runs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    seeds = [episode["seed"] for episode in controller_runs["rl"]]
    by_label = {label: {episode["seed"]: episode for episode in episodes} for label, episodes in controller_runs.items()}
    wins = {"rl": 0, "heuristic": 0, "greedy": 0, "ties": 0}
    for seed in seeds:
        candidates = []
        for label in ("rl", "heuristic", "greedy"):
            ep = by_label[label][seed]
            score = (
                1 if ep["correct_selection"] else 0,
                1 if ep["execution_success"] else 0,
                float(ep["reward_grasp"]),
                -float(ep["total_scene_time_s"]),
            )
            candidates.append((score, label))
        candidates.sort(reverse=True)
        if len(candidates) >= 2 and candidates[0][0] == candidates[1][0]:
            wins["ties"] += 1
        else:
            wins[candidates[0][1]] += 1
    return wins


def aggregate_report(
    *,
    comparison_root: Path,
    controller_runs: dict[str, list[dict[str, Any]]],
    summaries: dict[str, dict[str, Any]],
    seed_list: list[int],
    integrity_before: dict[str, Any],
    integrity_after: dict[str, Any],
) -> dict[str, Any]:
    fairness = verify_scene_equivalence(controller_runs)
    integrity = verify_fingerprints_unchanged(integrity_before, integrity_after)
    paired = paired_rows(controller_runs)
    wins = compare_wins(controller_runs)
    metrics_csv_path = comparison_root / "comparison_metrics.csv"
    csv_rows = []
    for label, episodes in controller_runs.items():
        for episode in episodes:
            csv_rows.append(metrics_row(label, episode))
    if csv_rows:
        with metrics_csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
    aggregate = {
        "seeds": seed_list,
        "fairness": fairness,
        "integrity": integrity,
        "controller_summaries": summaries,
        "paired_scene_rows": paired,
        "paired_win_loss_tie": wins,
    }
    write_summary_json(comparison_root / "comparison_report.json", aggregate)
    report_lines = []
    report_lines.append("# Real Gazebo Controller Comparison\n")
    report_lines.append("## 1. Executive summary\n")
    best_ordering = max(summaries.values(), key=lambda item: item["ordering_accuracy"])
    best_execution = max(summaries.values(), key=lambda item: item["execution_success_rate"])
    fastest = min(summaries.values(), key=lambda item: item["average_total_scene_time_s"] or float("inf"))
    report_lines.append(f"- Best ordering accuracy: `{best_ordering['controller_label']}` ({best_ordering['ordering_accuracy_count']}/{best_ordering['scene_count']})")
    report_lines.append(f"- Best motion execution success: `{best_execution['controller_label']}` ({best_execution['execution_success_count']}/{best_execution['scene_count']})")
    report_lines.append(f"- Fastest total runtime: `{fastest['controller_label']}` ({fastest['average_total_scene_time_s']:.2f} s average scene time)")
    report_lines.append("- Physical pickup and retrieval are still not confirmed metrics in this evaluation.\n")
    report_lines.append("## 2. Controller definitions\n")
    report_lines.append("- RL ordering: deterministic argmax from the trained `gazebo_ordering_v2` checkpoint probabilities.")
    report_lines.append("- RL grasp: deterministic mean action from the trained `gazebo_grasp_sac` checkpoint through the existing bounded action mapping.")
    report_lines.append("- Heuristic ordering: exact requested-class match, then lowest risk, then lowest difficulty, then shortest Cartesian distance to `HOME_READY`, then stable index.")
    report_lines.append("- Heuristic grasp: centered tool pose, zero local correction, tool-yaw-following through the existing motion bridge, fixed class-specific close fraction.")
    report_lines.append("- Greedy ordering cost: `distance + 0.75*risk + 0.55*difficulty + 0.01*stable_index + wrong_class_penalty(100)` when a requested-class match exists.")
    report_lines.append("- Greedy grasp: bounded candidate search over small `dx, dy, dz, dyaw, close_fraction` sets, minimizing `25*offset + 4*|dyaw| + 2*|close-preferred| + 3*risk + 2*difficulty + boundary_penalty`.\n")
    report_lines.append("## 3. Fairness verification\n")
    report_lines.append(f"- Seed list: `{seed_list}`")
    report_lines.append(f"- Reset mode: `relaunch`")
    report_lines.append(f"- Motion mode: `full`")
    report_lines.append(f"- Scene generation equivalent across controllers: `{fairness['scene_equivalent']}`")
    report_lines.append(f"- Checkpoint and state files unchanged: `{integrity['unchanged']}`\n")
    report_lines.append("## 4. Aggregate comparison table\n")
    aggregate_rows = []
    for label in ("rl", "heuristic", "greedy"):
        summary = summaries[label]
        aggregate_rows.append(
            {
                "controller": label,
                "ordering accuracy": f"{summary['ordering_accuracy_count']}/{summary['scene_count']} ({summary['ordering_accuracy']*100:.1f}%)",
                "execution success": f"{summary['execution_success_count']}/{summary['scene_count']} ({summary['execution_success_rate']*100:.1f}%)",
                "avg total reward": f"{summary['average_total_reward']:.3f}",
                "avg ordering reward": f"{summary['average_ordering_reward']:.3f}",
                "avg grasp reward": f"{summary['average_grasp_reward']:.3f}",
                "avg planning time s": f"{summary['average_planning_time_s']:.2f}" if summary['average_planning_time_s'] is not None else "n/a",
                "avg scene time s": f"{summary['average_total_scene_time_s']:.2f}" if summary['average_total_scene_time_s'] is not None else "n/a",
                "infra failures": f"{summary['infrastructure_failure_count']}/{summary['scene_count']}",
            }
        )
    report_lines.append(markdown_table(list(aggregate_rows[0].keys()), aggregate_rows))
    report_lines.append("\n## 5. Paired 10-scene table\n")
    report_lines.append(markdown_table(list(paired[0].keys()), paired))
    report_lines.append("\n## 6. Per-tool analysis\n")
    for label in ("rl", "heuristic", "greedy"):
        report_lines.append(f"### {label}\n")
        rows = []
        for tool_class, payload in summaries[label]["per_requested_class"].items():
            rows.append(
                {
                    "requested class": tool_class,
                    "scenes": payload["scene_count"],
                    "ordering accuracy": f"{payload['ordering_accuracy_count']}/{payload['scene_count']} ({payload['ordering_accuracy']*100:.1f}%)",
                    "execution success": f"{payload['execution_success_count']}/{payload['scene_count']} ({payload['execution_success_rate']*100:.1f}%)",
                    "avg grasp reward": f"{payload['average_grasp_reward']:.3f}",
                    "avg planning time s": f"{payload['average_planning_time_s']:.2f}" if payload["average_planning_time_s"] is not None else "n/a",
                    "failure reasons": ", ".join(payload["failure_reasons"]) or "none",
                }
            )
        report_lines.append(markdown_table(list(rows[0].keys()), rows))
        report_lines.append("")
    report_lines.append("## 7. Failure analysis\n")
    for label, episodes in controller_runs.items():
        failure_counts: dict[str, int] = {}
        for episode in episodes:
            key = str(episode.get("failure_reason") or "none")
            failure_counts[key] = failure_counts.get(key, 0) + 1
        report_lines.append(f"- `{label}` failure reasons: {failure_counts}")
    report_lines.append("\n## 8. Interpretation\n")
    report_lines.append(f"- Paired win/loss/tie counts: `{wins}`")
    report_lines.append("- Ordering comparisons are meaningful for requested-class selection because seeds were matched and scenes were regenerated from the same spawn plan.")
    report_lines.append("- Execution success still means successful motion-sequence execution, not confirmed physical pickup.")
    report_lines.append("- The recommended deployment controller should prioritize execution success and deterministic behavior, not only ordering accuracy.")
    report_lines.append("\n## 9. Limitations\n")
    report_lines.append("- Only 10 scenes per controller.")
    report_lines.append("- No confirmed physical pickup, retention, or retrieval ground-truth metric.")
    report_lines.append("- Execution success is not equivalent to pickup success.")
    report_lines.append("- Simulation-only comparison.")
    report_lines.append(f"- Scene mismatch observed: `{not fairness['scene_equivalent']}`")
    report_lines.append("\n## 10. Recommendation\n")
    rl_summary = summaries["rl"]
    heuristic_summary = summaries["heuristic"]
    greedy_summary = summaries["greedy"]
    recommendation = "other hybrid"
    if rl_summary["ordering_accuracy"] > max(heuristic_summary["ordering_accuracy"], greedy_summary["ordering_accuracy"]) and heuristic_summary["execution_success_rate"] >= max(rl_summary["execution_success_rate"], greedy_summary["execution_success_rate"]):
        recommendation = "RL ordering + heuristic grasp"
    elif heuristic_summary["ordering_accuracy"] >= rl_summary["ordering_accuracy"] and heuristic_summary["execution_success_rate"] >= rl_summary["execution_success_rate"]:
        recommendation = "full heuristic"
    elif greedy_summary["average_total_scene_time_s"] < min(rl_summary["average_total_scene_time_s"], heuristic_summary["average_total_scene_time_s"]):
        recommendation = "full greedy"
    report_lines.append(f"- Recommended controller based on these 30 real Gazebo scenes: `{recommendation}`")
    report_lines.append("- Use this only as a measured small-sample recommendation, not a definitive statistical ranking.")
    report_path = comparison_root / "comparison_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return aggregate


def zip_directory(root: Path) -> Path:
    archive_base = root.parent / root.name
    archive_path = Path(shutil.make_archive(str(archive_base), "zip", root_dir=root))
    return archive_path


def main():
    args = parse_args()
    seeds = parse_seeds(args.evaluation_seeds, args.episodes)
    specs = controller_specifications(args)
    comparison_root = comparison_dir(args)
    comparison_root.mkdir(parents=True, exist_ok=True)
    write_summary_json(comparison_root / "seeds.json", {"seeds": seeds})

    if args.aggregate_only:
        integrity_before = _load_json(comparison_root / "checkpoint_integrity_before.json")
        if not integrity_before:
            raise SystemExit("Missing checkpoint_integrity_before.json in comparison directory")
        integrity_after = fingerprint_paths(args.ordering_checkpoint_prefix, args.grasp_checkpoint_prefix)
        write_summary_json(comparison_root / "checkpoint_integrity_after.json", integrity_after)
        controller_runs: dict[str, list[dict[str, Any]]] = {}
        summaries: dict[str, dict[str, Any]] = {}
        for label in ("rl", "heuristic", "greedy"):
            controller_dir = comparison_root / label
            summary_path = controller_dir / "summary.json"
            if not summary_path.is_file():
                raise SystemExit(f"Missing {summary_path}")
            summaries[label] = _load_json(summary_path)
            episodes = []
            for episode_path in sorted(controller_dir.glob("episode_*_seed_*.json")):
                episodes.append(_load_json(episode_path))
            if len(episodes) != len(seeds):
                raise SystemExit(f"{label} has {len(episodes)} episodes, expected {len(seeds)}")
            controller_runs[label] = episodes
        aggregate = aggregate_report(
            comparison_root=comparison_root,
            controller_runs=controller_runs,
            summaries=summaries,
            seed_list=seeds,
            integrity_before=integrity_before,
            integrity_after=integrity_after,
        )
        archive_path = zip_directory(comparison_root)
        save_json(
            comparison_root / "comparison_archive.json",
            {
                "comparison_root": str(comparison_root),
                "zip_path": str(archive_path),
                "aggregate_summary_path": str(comparison_root / "comparison_report.json"),
            },
        )
        print(json.dumps({"comparison_root": str(comparison_root), "zip_path": str(archive_path), "aggregate": aggregate}, indent=2))
        return

    integrity_before_path = comparison_root / "checkpoint_integrity_before.json"
    if integrity_before_path.is_file():
        integrity_before = _load_json(integrity_before_path)
    else:
        integrity_before = fingerprint_paths(args.ordering_checkpoint_prefix, args.grasp_checkpoint_prefix)
        write_summary_json(integrity_before_path, integrity_before)

    for spec in specs:
        cleanup_stale_processes()
        episodes, summary = run_controller_eval(
            args=args,
            label=spec["label"],
            ordering_controller=spec["ordering_controller"],
            grasp_controller=spec["grasp_controller"],
            seeds=seeds,
            ordering_prefix=args.ordering_checkpoint_prefix,
            grasp_prefix=args.grasp_checkpoint_prefix,
            comparison_root=comparison_root,
        )
        print(
            json.dumps(
                {
                    "comparison_root": str(comparison_root),
                    "label": spec["label"],
                    "episode_count": len(episodes),
                    "summary_path": str(comparison_root / spec["label"] / "summary.json"),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
