from __future__ import annotations

import argparse
import hashlib
import json
import signal
import shutil
import statistics
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from maira_tool_handover.rl.evaluation_metrics import write_episode_csv, write_report_txt, write_summary_json
from maira_tool_handover.rl.gazebo_online_policies import GraspRLAgent, OrderingRLAgent
from maira_tool_handover.rl.gazebo_rl_control_layer import GazeboControlDecision, GazeboRLControlLayer
from maira_tool_handover.rl.gazebo_rl_env import GazeboRLEnv, GazeboRLEnvConfig
from maira_tool_handover.rl.gazebo_tool_scene_manager import GazeboPoseQueryError
from maira_tool_handover.rl.rl_config import LOG_DIR, POLICY_DIR, ensure_rl_dirs


GAZEBO_ONLINE_ROOT = LOG_DIR / "gazebo_online_rl"
LATEST_ONLINE_SUMMARY = GAZEBO_ONLINE_ROOT / "latest_gazebo_online_rl_summary.json"
CURRENT_PROGRESS_PATH = GAZEBO_ONLINE_ROOT / "current_training_progress.json"
ENVIRONMENT_STATE_PATH = POLICY_DIR / "gazebo_environment_training_state.json"
ARCHIVE_ROOT = POLICY_DIR / "archive"

DEFAULT_ORDERING_PREFIX = "gazebo_ordering_ppo"
DEFAULT_GRASP_PREFIX = "gazebo_grasp_sac"
LEGACY_ORDERING_STATE_PATH = POLICY_DIR / "gazebo_ordering_training_state.json"
LEGACY_GRASP_STATE_PATH = POLICY_DIR / "gazebo_grasp_training_state.json"


@dataclass
class ControllerPaths:
    prefix: str
    latest: Path
    best: Path
    state: Path


@dataclass
class ControllerInit:
    initialization: str
    checkpoint_loaded: bool
    checkpoint_path: str | None
    training_episode_count: int
    best_reward: float
    state_path: Path
    latest_path: Path
    best_path: Path


@dataclass
class EnvironmentState:
    global_environment_episode_index: int
    latest_run_dir: str | None
    total_infrastructure_failures: int
    last_completed_time: str | None


@dataclass
class StopState:
    stop_requested: bool = False
    signal_name: str | None = None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-ordering", action="store_true")
    parser.add_argument("--resume-grasp", action="store_true")
    parser.add_argument("--reset-ordering", action="store_true")
    parser.add_argument("--reset-grasp", action="store_true")
    parser.add_argument("--ordering-checkpoint-prefix", type=str, default=DEFAULT_ORDERING_PREFIX)
    parser.add_argument("--grasp-checkpoint-prefix", type=str, default=DEFAULT_GRASP_PREFIX)
    parser.add_argument("--initialization-check-only", action="store_true")
    parser.add_argument("--mode", choices=["full_gazebo_tools"], default="full_gazebo_tools")
    parser.add_argument("--train-ordering", action="store_true")
    parser.add_argument("--train-grasp", action="store_true")
    parser.add_argument("--train-both", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--gui-final", action="store_true")
    parser.add_argument("--post-episode-hold-sec", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--save-on-exit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--update-every", type=int, default=1)
    parser.add_argument("--ordering-updates-per-scene", type=int, default=1)
    parser.add_argument("--grasp-updates-per-scene", type=int, default=1)
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--num-tools", type=int, default=3)
    parser.add_argument("--tool-classes", type=str, default="hammer,screwdriver,wrench")
    parser.add_argument("--timeout-sec", type=int, default=300)
    parser.add_argument("--reset-mode", choices=["relaunch", "scene"], default="relaunch")
    parser.add_argument("--training-motion-mode", choices=["full"], default="full")
    parser.add_argument("--continue-run-dir", type=str, default="")
    parser.add_argument("--max-consecutive-infra-failures", type=int, default=5)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_run_dir(args) -> Path:
    if args.continue_run_dir:
        return Path(args.continue_run_dir)
    return GAZEBO_ONLINE_ROOT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def controller_paths(prefix: str, is_ordering: bool) -> ControllerPaths:
    latest = POLICY_DIR / f"{prefix}_latest.zip"
    best = POLICY_DIR / f"{prefix}_best.zip"
    if is_ordering and prefix == DEFAULT_ORDERING_PREFIX:
        state = LEGACY_ORDERING_STATE_PATH
    elif (not is_ordering) and prefix == DEFAULT_GRASP_PREFIX:
        state = LEGACY_GRASP_STATE_PATH
    else:
        state = POLICY_DIR / f"{prefix}_training_state.json"
    return ControllerPaths(prefix=prefix, latest=latest, best=best, state=state)


def resolve_mode_flags(args) -> tuple[bool, bool]:
    train_ordering = args.train_both or args.train_ordering
    train_grasp = args.train_both or args.train_grasp
    if args.eval_only:
        train_ordering = False
        train_grasp = False
    return train_ordering, train_grasp


def validate_args(args) -> None:
    if args.resume_ordering and args.reset_ordering:
        raise SystemExit("Conflicting flags: --resume-ordering and --reset-ordering")
    if args.resume_grasp and args.reset_grasp:
        raise SystemExit("Conflicting flags: --resume-grasp and --reset-grasp")
    if args.ordering_checkpoint_prefix == args.grasp_checkpoint_prefix:
        raise SystemExit("Ordering and grasp checkpoint prefixes must differ")
    if args.ordering_updates_per_scene < 1:
        raise SystemExit("--ordering-updates-per-scene must be >= 1")
    if args.grasp_updates_per_scene != 1:
        raise SystemExit("--grasp-updates-per-scene currently only supports the value 1")


def install_signal_handlers(stop_state: StopState):
    previous_handlers = {}

    def _handler(signum, _frame):
        stop_state.stop_requested = True
        stop_state.signal_name = signal.Signals(signum).name

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, _handler)
    return previous_handlers


def restore_signal_handlers(previous_handlers: dict[int, Any]) -> None:
    for signum, handler in previous_handlers.items():
        signal.signal(signum, handler)


def should_resume_controller(global_resume: bool, resume_flag: bool, reset_flag: bool) -> bool:
    if reset_flag:
        return False
    if resume_flag:
        return True
    return global_resume


def highest_episode_index() -> int:
    root = GAZEBO_ONLINE_ROOT
    if not root.exists():
        return 0
    best = 0
    for path in root.glob("run_*/episode_*.json"):
        try:
            best = max(best, int(path.stem.split("_")[-1]))
        except Exception:
            continue
    return best


def resolve_environment_state() -> EnvironmentState:
    payload = _load_json(ENVIRONMENT_STATE_PATH)
    progress = _load_json(CURRENT_PROGRESS_PATH)
    grasp_state = _load_json(LEGACY_GRASP_STATE_PATH)
    ordering_state = _load_json(LEGACY_ORDERING_STATE_PATH)
    environment_index = max(
        int(payload.get("global_environment_episode_index", 0)),
        int(progress.get("global_episode_index", 0)),
        int(grasp_state.get("global_episode_count", 0)),
        int(ordering_state.get("global_episode_count", 0)),
        highest_episode_index(),
    )
    return EnvironmentState(
        global_environment_episode_index=environment_index,
        latest_run_dir=payload.get("latest_run_dir") or progress.get("run_dir"),
        total_infrastructure_failures=int(payload.get("total_infrastructure_failures", progress.get("infrastructure_failure_count", 0))),
        last_completed_time=payload.get("last_completed_time"),
    )


def write_environment_state(state: EnvironmentState) -> None:
    write_summary_json(
        ENVIRONMENT_STATE_PATH,
        {
            "global_environment_episode_index": state.global_environment_episode_index,
            "latest_run_dir": state.latest_run_dir,
            "total_infrastructure_failures": state.total_infrastructure_failures,
            "last_completed_time": state.last_completed_time,
        },
    )


def sha256_for(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def maybe_archive_existing_ordering(prefix: str, environment_index: int, reset_requested: bool) -> str | None:
    if not reset_requested:
        return None
    reason = f"ordering_reset_after_{environment_index}_environment_episodes"
    candidates = [
        POLICY_DIR / f"{prefix}_latest.zip",
        POLICY_DIR / f"{prefix}_best.zip",
        controller_paths(prefix, is_ordering=True).state,
    ]
    legacy_candidates = [
        POLICY_DIR / "gazebo_ordering_ppo_latest_old.zip",
        POLICY_DIR / "gazebo_ordering_ppo_best_old.zip",
        POLICY_DIR / "gazebo_ordering_training_state_old.json",
        POLICY_DIR / "archived_pre_ordering_reset/gazebo_ordering_ppo_latest.zip",
        POLICY_DIR / "archived_pre_ordering_reset/gazebo_ordering_ppo_best.zip",
        POLICY_DIR / "archived_pre_ordering_reset/gazebo_ordering_training_state.json",
    ]
    sources = [path for path in candidates + legacy_candidates if path.is_file()]
    if not sources:
        return None

    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    for manifest_path in ARCHIVE_ROOT.glob("ordering_pre_v2_*/archive_manifest.json"):
        manifest = _load_json(manifest_path)
        if manifest.get("reason") == reason:
            return str(manifest_path.parent)

    archive_dir = ARCHIVE_ROOT / f"ordering_pre_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    archive_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries = []
    for source in sources:
        target = archive_dir / source.name
        if not target.exists():
            shutil.copy2(source, target)
        manifest_entries.append(
            {
                "source_path": str(source),
                "archived_path": str(target),
                "file_size": target.stat().st_size,
                "sha256": sha256_for(target),
            }
        )
    previous_state = _load_json(controller_paths(prefix, is_ordering=True).state)
    manifest = {
        "archive_timestamp": datetime.now().isoformat(),
        "reason": reason,
        "source_paths": [str(path) for path in sources],
        "files": manifest_entries,
        "previous_global_episode_count": int(previous_state.get("global_episode_count", environment_index)),
        "previous_best_reward": previous_state.get("best_total_reward"),
    }
    write_summary_json(archive_dir / "archive_manifest.json", manifest)
    return str(archive_dir)


def initialize_ordering_agent(obs_dim: int, action_dim: int, resume_requested: bool, paths: ControllerPaths) -> tuple[OrderingRLAgent, ControllerInit]:
    loaded = False
    checkpoint_path = None
    state_payload = _load_json(paths.state)
    if resume_requested and paths.latest.is_file():
        agent = OrderingRLAgent.load(paths.latest)
        loaded = True
        checkpoint_path = str(paths.latest)
        initialization = "resumed"
    else:
        agent = OrderingRLAgent(obs_dim, action_dim)
        initialization = "fresh"
    training_episode_count = int(state_payload.get("training_episode_count", state_payload.get("global_episode_count", 0 if initialization == "fresh" else 0)))
    best_reward = float(state_payload.get("best_ordering_reward", state_payload.get("best_total_reward", float("-inf"))))
    return agent, ControllerInit(
        initialization=initialization,
        checkpoint_loaded=loaded,
        checkpoint_path=checkpoint_path,
        training_episode_count=training_episode_count if initialization == "resumed" else 0,
        best_reward=best_reward,
        state_path=paths.state,
        latest_path=paths.latest,
        best_path=paths.best,
    )


def initialize_grasp_agent(obs_dim: int, resume_requested: bool, paths: ControllerPaths) -> tuple[GraspRLAgent, ControllerInit]:
    action_low = np.asarray([-0.02, -0.02, -0.01, -0.35, 0.0], dtype=np.float32)
    action_high = np.asarray([0.02, 0.02, 0.01, 0.35, 1.0], dtype=np.float32)
    loaded = False
    checkpoint_path = None
    state_payload = _load_json(paths.state)
    if resume_requested and paths.latest.is_file():
        agent = GraspRLAgent.load(paths.latest)
        loaded = True
        checkpoint_path = str(paths.latest)
        initialization = "resumed"
    else:
        agent = GraspRLAgent(obs_dim, action_low, action_high)
        initialization = "fresh"
    training_episode_count = int(state_payload.get("training_episode_count", state_payload.get("global_episode_count", 0 if initialization == "fresh" else 0)))
    best_reward = float(state_payload.get("best_grasp_reward", state_payload.get("best_total_reward", float("-inf"))))
    return agent, ControllerInit(
        initialization=initialization,
        checkpoint_loaded=loaded,
        checkpoint_path=checkpoint_path,
        training_episode_count=training_episode_count if initialization == "resumed" else 0,
        best_reward=best_reward,
        state_path=paths.state,
        latest_path=paths.latest,
        best_path=paths.best,
    )


def initialization_summary_payload(
    *,
    ordering_init: ControllerInit,
    grasp_init: ControllerInit,
    environment_state: EnvironmentState,
    ordering_prefix: str,
    grasp_prefix: str,
    archive_dir: str | None,
) -> dict[str, Any]:
    return {
        "ordering_initialization": ordering_init.initialization,
        "grasp_initialization": grasp_init.initialization,
        "ordering_checkpoint_loaded": ordering_init.checkpoint_loaded,
        "grasp_checkpoint_loaded": grasp_init.checkpoint_loaded,
        "ordering_start_episode_count": ordering_init.training_episode_count,
        "grasp_start_episode_count": grasp_init.training_episode_count,
        "run_global_episode_start": environment_state.global_environment_episode_index,
        "ordering_checkpoint_prefix": ordering_prefix,
        "grasp_checkpoint_prefix": grasp_prefix,
        "ordering_latest_checkpoint": str(ordering_init.latest_path),
        "grasp_latest_checkpoint": str(grasp_init.latest_path),
        "ordering_best_checkpoint": str(ordering_init.best_path),
        "grasp_best_checkpoint": str(grasp_init.best_path),
        "ordering_state_path": str(ordering_init.state_path),
        "grasp_state_path": str(grasp_init.state_path),
        "archived_ordering_checkpoint_directory": archive_dir,
    }


def episode_row(episode_json: dict[str, Any]) -> dict[str, Any]:
    metrics = episode_json.get("metrics") or {}
    tracking = metrics.get("tracking_error") or {}
    smoothness = metrics.get("smoothness") or {}
    phase_timings = episode_json.get("phase_timings") or {}
    return {
        "global_environment_episode_index": episode_json["global_environment_episode_index"],
        "run_episode_index": episode_json["run_episode_index"],
        "execution_success": episode_json["execution_success"],
        "reach_success": episode_json["reach_success"],
        "ordering_policy": episode_json["ordering_policy"],
        "grasp_policy": episode_json["grasp_policy"],
        "selected_tool_name": episode_json["selected_tool_name"],
        "requested_tool_class": episode_json.get("requested_tool_class"),
        "selected_tool_class": episode_json.get("selected_tool_class"),
        "correct_selection": episode_json.get("correct_selection"),
        "reward_ordering": episode_json["reward_ordering"],
        "reward_grasp": episode_json["reward_grasp"],
        "joint_cost": metrics.get("joint_cost"),
        "makespan": metrics.get("makespan"),
        "final_position_error_m": tracking.get("final_position_error_m"),
        "final_orientation_error_rad": tracking.get("final_orientation_error_rad"),
        "mean_joint_delta": smoothness.get("mean_joint_delta"),
        "max_joint_delta": smoothness.get("max_joint_delta"),
        "jerk_proxy": smoothness.get("jerk_proxy"),
        "operational_latency_s": metrics.get("operational_latency_s"),
        "failure_reason": episode_json.get("failure_reason"),
        "policy_update_performed": episode_json.get("policy_update_performed"),
        "infrastructure_failure": episode_json.get("infrastructure_failure"),
        "mapped_close_fraction": episode_json.get("mapped_close_fraction"),
        "ordering_training_episode_count": episode_json.get("ordering_training_episode_count"),
        "grasp_training_episode_count": episode_json.get("grasp_training_episode_count"),
        "total_episode_s": phase_timings.get("total_episode_s"),
        "tool_spawn_s": phase_timings.get("tool_spawn_s"),
        "pose_query_s": phase_timings.get("pose_query_s"),
        "motion_execution_s": phase_timings.get("motion_execution_s"),
        "motion_planning_s": phase_timings.get("motion_planning_s"),
    }


def cheap_ordering_reward(selected_tool: dict[str, Any], requested_tool_class: str | None) -> tuple[float, dict[str, Any]]:
    correct_selection = bool(selected_tool.get("class") == requested_tool_class)
    selection_reward = 80.0 if correct_selection else -80.0
    risk_bonus = 6.0 * (1.0 - float(selected_tool.get("risk", 0.0))) if correct_selection else 0.0
    difficulty_bonus = 4.0 * (1.0 - float(selected_tool.get("difficulty", 0.0))) if correct_selection else 0.0
    total = selection_reward + risk_bonus + difficulty_bonus
    return float(total), {
        "total": float(total),
        "selection_reward": float(selection_reward),
        "risk_bonus": float(risk_bonus),
        "difficulty_bonus": float(difficulty_bonus),
        "requested_tool_class": requested_tool_class,
        "selected_tool_class": selected_tool.get("class"),
        "correct_selection": correct_selection,
        "semantic_only": True,
    }


def aggregate_phase_metric(records: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for record in records:
        phase_timings = record.get("phase_timings") or {}
        value = phase_timings.get(key)
        if value is not None:
            values.append(float(value))
    return values


def summarize(
    run_dir: Path,
    episode_records: list[dict[str, Any]],
    environment_state: EnvironmentState,
    ordering_init: ControllerInit,
    grasp_init: ControllerInit,
    archive_dir: str | None,
    ordering_prefix: str,
    grasp_prefix: str,
    reset_mode: str,
    ordering_updates_per_scene: int,
    grasp_updates_per_scene: int,
    total_wall_time_s: float,
    baseline_average_scene_time_s: float | None = None,
) -> dict[str, Any]:
    joint_costs = [r.get("metrics", {}).get("joint_cost") for r in episode_records if r.get("metrics")]
    makespans = [r.get("metrics", {}).get("makespan") for r in episode_records if r.get("metrics")]
    latencies = [r.get("metrics", {}).get("operational_latency_s") for r in episode_records if r.get("metrics")]
    rewards = [float(r["reward_ordering"]) + float(r["reward_grasp"]) for r in episode_records]
    success_count = sum(1 for r in episode_records if r.get("execution_success"))
    correct_selection_count = sum(1 for r in episode_records if r.get("correct_selection"))
    infrastructure_failure_count = sum(1 for r in episode_records if r.get("infrastructure_failure"))
    ordering_counts = [int(r.get("ordering_training_episode_count", 0)) for r in episode_records]
    grasp_counts = [int(r.get("grasp_training_episode_count", 0)) for r in episode_records]
    scene_times = aggregate_phase_metric(episode_records, "total_episode_s")
    scene_reset_times = aggregate_phase_metric(episode_records, "scene_reset_s")
    relaunch_times = aggregate_phase_metric(episode_records, "bringup_startup_s")
    fallback_relaunch_count = sum(1 for r in episode_records if r.get("fallback_relaunch_used"))
    ordering_update_gain = (
        max(0, ordering_counts[-1] - ordering_init.training_episode_count) if ordering_counts else 0
    )
    grasp_update_gain = (
        max(0, grasp_counts[-1] - grasp_init.training_episode_count) if grasp_counts else 0
    )
    average_scene_time = float(statistics.fmean(scene_times)) if scene_times else None
    return {
        "run_dir": str(run_dir),
        "episodes_in_run": len(episode_records),
        "global_environment_episode_index": environment_state.global_environment_episode_index,
        "reset_mode": reset_mode,
        "ordering_updates_per_scene": ordering_updates_per_scene,
        "grasp_updates_per_scene": grasp_updates_per_scene,
        "loaded_ordering_checkpoint": ordering_init.checkpoint_loaded,
        "loaded_grasp_checkpoint": grasp_init.checkpoint_loaded,
        "ordering_initialization": ordering_init.initialization,
        "grasp_initialization": grasp_init.initialization,
        "ordering_checkpoint_prefix": ordering_prefix,
        "grasp_checkpoint_prefix": grasp_prefix,
        "ordering_algorithm": OrderingRLAgent.algorithm_name,
        "grasp_algorithm": GraspRLAgent.algorithm_name,
        "success_count": success_count,
        "correct_selection_count": correct_selection_count,
        "infrastructure_failure_count": infrastructure_failure_count,
        "completion_rate": (success_count / len(episode_records)) if episode_records else 0.0,
        "correct_selection_rate": (correct_selection_count / len(episode_records)) if episode_records else 0.0,
        "average_total_reward": float(statistics.fmean(rewards)) if rewards else 0.0,
        "average_joint_cost": float(statistics.fmean(joint_costs)) if joint_costs else None,
        "average_makespan": float(statistics.fmean(makespans)) if makespans else None,
        "average_latency_s": float(statistics.fmean(latencies)) if latencies else None,
        "total_wall_time_s": float(total_wall_time_s),
        "average_wall_time_per_scene_s": average_scene_time,
        "median_wall_time_per_scene_s": float(statistics.median(scene_times)) if scene_times else None,
        "ordering_updates_per_hour": float(ordering_update_gain * 3600.0 / total_wall_time_s) if total_wall_time_s > 0 else None,
        "grasp_updates_per_hour": float(grasp_update_gain * 3600.0 / total_wall_time_s) if total_wall_time_s > 0 else None,
        "scene_reset_success_rate": (
            sum(1 for r in episode_records if r.get("scene_reset_success")) / len(episode_records)
        ) if episode_records else None,
        "fallback_relaunch_count": fallback_relaunch_count,
        "average_scene_reset_time_s": float(statistics.fmean(scene_reset_times)) if scene_reset_times else None,
        "average_full_relaunch_time_s": float(statistics.fmean(relaunch_times)) if relaunch_times else None,
        "speedup_vs_relaunch": (
            float(baseline_average_scene_time_s / average_scene_time)
            if baseline_average_scene_time_s and average_scene_time and average_scene_time > 0
            else None
        ),
        "ordering_training_episode_count_end": ordering_counts[-1] if ordering_counts else ordering_init.training_episode_count,
        "grasp_training_episode_count_end": grasp_counts[-1] if grasp_counts else grasp_init.training_episode_count,
        "source_grasp_checkpoint": grasp_init.checkpoint_path,
        "archived_ordering_checkpoint_directory": archive_dir,
        "physics_grasp_available": False,
        "retrieval_success_available": False,
    }


def write_progress(
    *,
    run_dir: Path,
    status: str,
    requested_run_episodes: int,
    completed_run_episodes: int,
    environment_state: EnvironmentState,
    ordering_training_episode_count: int,
    grasp_training_episode_count: int,
    episode_records: list[dict[str, Any]],
    consecutive_infrastructure_failures: int,
    last_checkpoint_time: str | None,
    last_episode_file: str | None,
    last_error: str | None,
) -> None:
    recent = episode_records[-20:]
    progress = {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "status": status,
        "requested_run_episodes": requested_run_episodes,
        "completed_run_episodes": completed_run_episodes,
        "global_episode_index": environment_state.global_environment_episode_index,
        "ordering_training_episode_count": ordering_training_episode_count,
        "grasp_training_episode_count": grasp_training_episode_count,
        "execution_success_count": sum(1 for r in episode_records if r.get("execution_success")),
        "correct_selection_count": sum(1 for r in episode_records if r.get("correct_selection")),
        "infrastructure_failure_count": sum(1 for r in episode_records if r.get("infrastructure_failure")),
        "consecutive_infrastructure_failures": consecutive_infrastructure_failures,
        "average_reward": float(statistics.fmean(float(r["reward_ordering"]) + float(r["reward_grasp"]) for r in episode_records)) if episode_records else 0.0,
        "rolling_20_execution_success_rate": (sum(1 for r in recent if r.get("execution_success")) / len(recent)) if recent else 0.0,
        "rolling_20_correct_selection_rate": (sum(1 for r in recent if r.get("correct_selection")) / len(recent)) if recent else 0.0,
        "last_checkpoint_time": last_checkpoint_time,
        "last_episode_file": last_episode_file,
        "last_error": last_error,
    }
    write_summary_json(CURRENT_PROGRESS_PATH, progress)


def is_recoverable_infrastructure_error(exc: Exception) -> bool:
    if isinstance(exc, GazeboPoseQueryError):
        return True
    text = repr(exc)
    markers = [
        "final_pose_query_timeout",
        "Failed to spawn tools after Gazebo bringup",
        "Tool spawn timed out",
        "Gazebo pose query failed",
        "TimeoutExpired",
    ]
    return any(marker in text for marker in markers)


def maybe_save_controller_states(
    *,
    train_ordering: bool,
    train_grasp: bool,
    ordering_agent: OrderingRLAgent,
    grasp_agent: GraspRLAgent,
    ordering_paths: ControllerPaths,
    grasp_paths: ControllerPaths,
    ordering_training_episode_count: int,
    grasp_training_episode_count: int,
    environment_state: EnvironmentState,
    ordering_best_reward: float,
    grasp_best_reward: float,
    ordering_improved: bool,
    grasp_improved: bool,
) -> None:
    if train_ordering:
        ordering_agent.save(ordering_paths.latest, extra={"global_environment_episode_index": environment_state.global_environment_episode_index})
        if ordering_improved:
            ordering_agent.save(ordering_paths.best, extra={"global_environment_episode_index": environment_state.global_environment_episode_index})
        write_summary_json(
            ordering_paths.state,
            {
                "global_episode_count": environment_state.global_environment_episode_index,
                "training_episode_count": ordering_training_episode_count,
                "best_ordering_reward": ordering_best_reward,
                "latest_checkpoint": str(ordering_paths.latest),
                "best_checkpoint": str(ordering_paths.best),
                "algorithm": OrderingRLAgent.algorithm_name,
            },
        )
    if train_grasp:
        grasp_agent.save(grasp_paths.latest, extra={"global_environment_episode_index": environment_state.global_environment_episode_index})
        if grasp_improved:
            grasp_agent.save(grasp_paths.best, extra={"global_environment_episode_index": environment_state.global_environment_episode_index})
        write_summary_json(
            grasp_paths.state,
            {
                "global_episode_count": environment_state.global_environment_episode_index,
                "training_episode_count": grasp_training_episode_count,
                "best_grasp_reward": grasp_best_reward,
                "latest_checkpoint": str(grasp_paths.latest),
                "best_checkpoint": str(grasp_paths.best),
                "algorithm": GraspRLAgent.algorithm_name,
            },
        )


def main():
    args = parse_args()
    validate_args(args)
    ensure_rl_dirs()
    GAZEBO_ONLINE_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = build_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ordering, train_grasp = resolve_mode_flags(args)
    ordering_resume = should_resume_controller(args.resume, args.resume_ordering, args.reset_ordering)
    grasp_resume = should_resume_controller(args.resume, args.resume_grasp, args.reset_grasp)

    environment_state = resolve_environment_state()
    archive_dir = maybe_archive_existing_ordering(args.ordering_checkpoint_prefix, environment_state.global_environment_episode_index, args.reset_ordering)
    ordering_paths = controller_paths(args.ordering_checkpoint_prefix, is_ordering=True)
    grasp_paths = controller_paths(args.grasp_checkpoint_prefix, is_ordering=False)

    ordering_obs_dim = max(5, args.num_tools) * 10 + 4
    ordering_action_dim = max(5, args.num_tools)
    grasp_obs_dim = 9
    ordering_agent, ordering_init = initialize_ordering_agent(ordering_obs_dim, ordering_action_dim, ordering_resume, ordering_paths)
    grasp_agent, grasp_init = initialize_grasp_agent(grasp_obs_dim, grasp_resume, grasp_paths)

    init_payload = initialization_summary_payload(
        ordering_init=ordering_init,
        grasp_init=grasp_init,
        environment_state=environment_state,
        ordering_prefix=args.ordering_checkpoint_prefix,
        grasp_prefix=args.grasp_checkpoint_prefix,
        archive_dir=archive_dir,
    )
    print(json.dumps(init_payload, indent=2, sort_keys=True), flush=True)
    if args.initialization_check_only:
        write_environment_state(environment_state)
        return

    tool_classes = [item.strip() for item in args.tool_classes.split(",") if item.strip()]
    stop_state = StopState()
    previous_handlers = install_signal_handlers(stop_state)
    base_env = GazeboRLEnv(
        GazeboRLEnvConfig(
            headless=args.headless and not args.gui_final,
            gui_final=args.gui_final,
            post_episode_hold_sec=args.post_episode_hold_sec if args.gui_final else 0,
            timeout_sec=args.timeout_sec,
            reset_mode=args.reset_mode,
            num_tools=args.num_tools,
            tool_classes=tool_classes,
            seed=args.seed,
            training_motion_mode=args.training_motion_mode,
        )
    )

    ordering_training_episode_count = ordering_init.training_episode_count
    grasp_training_episode_count = grasp_init.training_episode_count
    ordering_best_reward = ordering_init.best_reward
    grasp_best_reward = grasp_init.best_reward
    episode_records: list[dict[str, Any]] = []
    consecutive_infrastructure_failures = 0
    last_checkpoint_time = None
    last_error = None
    last_episode_file = None
    status = "running"
    dirty_since_last_save = False
    run_started_at = time.monotonic()

    write_progress(
        run_dir=run_dir,
        status=status,
        requested_run_episodes=args.episodes,
        completed_run_episodes=0,
        environment_state=environment_state,
        ordering_training_episode_count=ordering_training_episode_count,
        grasp_training_episode_count=grasp_training_episode_count,
        episode_records=episode_records,
        consecutive_infrastructure_failures=consecutive_infrastructure_failures,
        last_checkpoint_time=last_checkpoint_time,
        last_episode_file=last_episode_file,
        last_error=last_error,
    )

    def save_controllers(force: bool, ordering_improved: bool = False, grasp_improved: bool = False):
        nonlocal dirty_since_last_save, last_checkpoint_time
        if not force and not dirty_since_last_save:
            return False
        maybe_save_controller_states(
            train_ordering=train_ordering,
            train_grasp=train_grasp,
            ordering_agent=ordering_agent,
            grasp_agent=grasp_agent,
            ordering_paths=ordering_paths,
            grasp_paths=grasp_paths,
            ordering_training_episode_count=ordering_training_episode_count,
            grasp_training_episode_count=grasp_training_episode_count,
            environment_state=environment_state,
            ordering_best_reward=ordering_best_reward,
            grasp_best_reward=grasp_best_reward,
            ordering_improved=ordering_improved,
            grasp_improved=grasp_improved,
        )
        dirty_since_last_save = False
        last_checkpoint_time = datetime.now().isoformat()
        return True

    try:
        for run_episode_index in range(1, args.episodes + 1):
            if stop_state.stop_requested:
                status = "stopped_by_user"
                break
            episode_wall_started = time.monotonic()
            active_seed = args.seed + environment_state.global_environment_episode_index + 1
            ordering_observation = None
            ordering_action_mask = None
            grasp_observation = None
            decision = None
            state = None
            phase_timings: dict[str, Any] = {}
            reset_metadata: dict[str, Any] = {}
            try:
                reset_started = time.monotonic()
                state = base_env.reset(seed=active_seed)
                phase_timings.update(state.get("phase_timings", {}))
                phase_timings["scene_reset_s"] = time.monotonic() - reset_started
                reset_metadata = state.get("reset_metadata", {})
                if stop_state.stop_requested:
                    status = "stopped_by_user"
                    break
                ordering_observation = np.asarray(state["ordering_observation"], dtype=np.float32)
                ordering_action_mask = np.asarray(state["ordering_action_mask"], dtype=np.float32)
                cheap_ordering_samples = []
                cheap_update_count = 0
                if train_ordering:
                    for sample_index in range(max(0, args.ordering_updates_per_scene - 1)):
                        if stop_state.stop_requested:
                            status = "stopped_by_user"
                            break
                        cheap_started = time.monotonic()
                        sample = base_env.sample_ordering_training_case(sample_index, active_seed)
                        sample_layer = GazeboRLControlLayer(
                            ordering_policy_name="ordering_rl_latest",
                            grasp_policy_name="grasp_fixed_close_baseline",
                            ordering_agent=ordering_agent,
                            grasp_agent=grasp_agent,
                        )
                        selection, selected_tool, _used_rl = sample_layer.choose_ordering(
                            ordering_observation=np.asarray(sample["ordering_observation"], dtype=np.float32),
                            action_mask=np.asarray(sample["ordering_action_mask"], dtype=np.float32),
                            tools=sample["tools"],
                        )
                        if selected_tool is None:
                            selected_tool = sample["tools"][0]
                        reward_ordering, reward_breakdown = cheap_ordering_reward(
                            selected_tool=selected_tool,
                            requested_tool_class=sample["requested_tool_class"],
                        )
                        cheap_ordering_samples.append(
                            {
                                "observation": np.asarray(sample["ordering_observation"], dtype=np.float32),
                                "action_mask": np.asarray(sample["ordering_action_mask"], dtype=np.float32),
                                "action": int(selection.action),
                                "reward": float(reward_ordering),
                                "requested_tool_class": sample["requested_tool_class"],
                                "selected_tool_class": selected_tool.get("class"),
                                "correct_selection": bool(reward_breakdown["correct_selection"]),
                                "ordering_logits": getattr(selection, "diagnostics", {}).get("logits"),
                                "ordering_probabilities": getattr(selection, "diagnostics", {}).get("probabilities"),
                                "ordering_entropy": getattr(selection, "diagnostics", {}).get("entropy"),
                                "reward_breakdown": reward_breakdown,
                            }
                        )
                        cheap_update_count += 1
                        phase_timings["ordering_decision_s"] = phase_timings.get("ordering_decision_s", 0.0) + (
                            time.monotonic() - cheap_started
                        )
                    if stop_state.stop_requested:
                        status = "stopped_by_user"
                        break
                control_layer = GazeboRLControlLayer(
                    ordering_policy_name="ordering_rl_latest" if train_ordering else "ordering_first_valid_baseline",
                    grasp_policy_name="grasp_rl_latest" if train_grasp else "grasp_fixed_close_baseline",
                    ordering_agent=ordering_agent,
                    grasp_agent=grasp_agent,
                )
                ordering_started = time.monotonic()
                ordering_selection, selected_tool, used_ordering_rl = control_layer.choose_ordering(
                    ordering_observation=ordering_observation,
                    action_mask=ordering_action_mask,
                    tools=state["tools"],
                )
                phase_timings["ordering_decision_s"] = phase_timings.get("ordering_decision_s", 0.0) + (
                    time.monotonic() - ordering_started
                )
                if selected_tool is None:
                    selected_tool = state["tools"][0]
                grasp_observation = base_env.build_grasp_observation(selected_tool)
                grasp_decision_started = time.monotonic()
                grasp_selection, used_grasp_rl = control_layer.choose_grasp(grasp_observation=grasp_observation)
                phase_timings["grasp_decision_s"] = time.monotonic() - grasp_decision_started
                decision = GazeboControlDecision(
                    ordering_action_index=int(ordering_selection.action),
                    selected_tool_name=selected_tool["name"],
                    ordering_log_prob=float(ordering_selection.log_prob),
                    ordering_diagnostics=dict(getattr(ordering_selection, "diagnostics", {}) or {}),
                    grasp_action=[float(v) for v in grasp_selection.action],
                    grasp_log_prob=float(grasp_selection.log_prob),
                    grasp_diagnostics=dict(getattr(grasp_selection, "diagnostics", {}) or {}),
                    used_ordering_rl=used_ordering_rl,
                    used_grasp_rl=used_grasp_rl,
                )
                scene_step_started = time.monotonic()
                _info, _total_reward, _terminated, _truncated, step_info = base_env.step(
                    ordering_action=decision.ordering_action_index,
                    grasp_action=decision.grasp_action,
                )
                phase_timings["motion_planning_s"] = float((step_info.get("motion_bridge") or {}).get("phase_timings", {}).get("motion_planning_s", 0.0))
                phase_timings["motion_execution_s"] = float((step_info.get("motion_bridge") or {}).get("phase_timings", {}).get("motion_execution_s", 0.0))
                phase_timings["gripper_execution_s"] = phase_timings.get("gripper_execution_s", 0.0) + float((step_info.get("motion_bridge") or {}).get("phase_timings", {}).get("gripper_execution_s", 0.0))
                phase_timings["final_pose_query_s"] = max(0.0, time.monotonic() - scene_step_started - phase_timings["motion_planning_s"] - phase_timings["motion_execution_s"])
            except Exception as exc:
                if not is_recoverable_infrastructure_error(exc):
                    raise
                environment_state.global_environment_episode_index += 1
                environment_state.total_infrastructure_failures += 1
                consecutive_infrastructure_failures += 1
                save_controllers(force=True, ordering_improved=False, grasp_improved=False)
                episode_payload = {
                    "global_episode_index": environment_state.global_environment_episode_index,
                    "global_environment_episode_index": environment_state.global_environment_episode_index,
                    "run_episode_index": run_episode_index,
                    "ordering_training_episode_count": ordering_training_episode_count,
                    "grasp_training_episode_count": grasp_training_episode_count,
                    "ordering_initialization": ordering_init.initialization,
                    "grasp_initialization": grasp_init.initialization,
                    "ordering_checkpoint_prefix": args.ordering_checkpoint_prefix,
                    "grasp_checkpoint_prefix": args.grasp_checkpoint_prefix,
                    "ordering_checkpoint_loaded": ordering_init.checkpoint_loaded,
                    "grasp_checkpoint_loaded": grasp_init.checkpoint_loaded,
                    "ordering_algorithm": OrderingRLAgent.algorithm_name,
                    "grasp_algorithm": GraspRLAgent.algorithm_name,
                    "spawned_tools": [],
                    "queried_tool_poses": [],
                    "requested_tools": [],
                    "requested_tool_class": None,
                    "requested_tool_index": None,
                    "ordering_observation": None,
                    "ordering_action_mask": None,
                    "ordering_action": None,
                    "ordering_logits": None,
                    "ordering_probabilities": None,
                    "ordering_entropy": None,
                    "selected_tool_name": None,
                    "selected_tool_class": None,
                    "selected_tool_index": None,
                    "correct_selection": False,
                    "class_mapping": {},
                    "grasp_observation": None,
                    "grasp_action": None,
                    "raw_grasp_action": None,
                    "bounded_grasp_action": None,
                    "action_mean": None,
                    "action_std": None,
                    "action_saturation_flags": None,
                    "mapped_close_fraction": None,
                    "final_pickup_pose": None,
                    "gripper_command_result": None,
                    "execution_success": False,
                    "reach_success": False,
                    "grasp_success": None,
                    "grasp_success_available": False,
                    "retrieval_success": None,
                    "retrieval_success_available": False,
                    "reward_ordering": 0.0,
                    "reward_grasp": 0.0,
                    "ordering_reward_breakdown": None,
                    "grasp_reward_breakdown": None,
                    "policy_update_performed": False,
                    "checkpoint_saved": True,
                    "metrics": None,
                    "failure_reason": "infrastructure_failure",
                    "ordering_policy": "ordering_rl_online",
                    "grasp_policy": "grasp_rl_online",
                    "ordering_update": None,
                    "grasp_update": None,
                    "ordering_updates_this_scene": 0,
                    "grasp_updates_this_scene": 0,
                    "cheap_ordering_samples_logged": [],
                    "motion_bridge": None,
                    "infrastructure_failure": True,
                    "infrastructure_failure_reason": str(exc),
                    "infrastructure_traceback": traceback.format_exc(),
                    "episode_recoverable": True,
                    "gazebo_restarted": True,
                    "consecutive_infrastructure_failures": consecutive_infrastructure_failures,
                    "initial_pose_query_success": False,
                    "final_pose_query_success": False,
                    "final_pose_query_error": repr(exc),
                    "pose_query_attempts": None,
                    "gripper_moved_detected": None,
                    "close_phase": None,
                    "persistent_stack_reused": reset_metadata.get("persistent_stack_reused"),
                    "scene_reset_success": reset_metadata.get("scene_reset_success"),
                    "scene_reset_failed": reset_metadata.get("scene_reset_failed"),
                    "fallback_relaunch_used": reset_metadata.get("fallback_relaunch_used"),
                    "phase_timings": phase_timings,
                }
                episode_file = run_dir / f"episode_{environment_state.global_environment_episode_index:06d}.json"
                write_summary_json(episode_file, episode_payload)
                episode_records.append(episode_payload)
                last_episode_file = str(episode_file)
                last_error = str(exc)
                environment_state.latest_run_dir = str(run_dir)
                environment_state.last_completed_time = datetime.now().isoformat()
                write_environment_state(environment_state)
                write_progress(
                    run_dir=run_dir,
                    status="running" if consecutive_infrastructure_failures < args.max_consecutive_infra_failures else "aborted_infrastructure",
                    requested_run_episodes=args.episodes,
                    completed_run_episodes=len(episode_records),
                    environment_state=environment_state,
                    ordering_training_episode_count=ordering_training_episode_count,
                    grasp_training_episode_count=grasp_training_episode_count,
                    episode_records=episode_records,
                    consecutive_infrastructure_failures=consecutive_infrastructure_failures,
                    last_checkpoint_time=last_checkpoint_time,
                    last_episode_file=last_episode_file,
                    last_error=last_error,
                )
                if consecutive_infrastructure_failures >= args.max_consecutive_infra_failures:
                    status = "aborted_infrastructure"
                    break
                base_env.close()
                continue

            ordering_update = None
            grasp_update = None
            cheap_update_results = []
            policy_update_performed = False
            ordering_updates_this_scene = 0
            grasp_updates_this_scene = 0
            if not stop_state.stop_requested:
                if train_ordering and run_episode_index % args.update_every == 0:
                    ordering_update_started = time.monotonic()
                    for sample in cheap_ordering_samples:
                        cheap_update_results.append(
                            ordering_agent.update(
                                observation=sample["observation"],
                                action_mask=sample["action_mask"],
                                action=sample["action"],
                                reward=float(sample["reward"]),
                            )
                        )
                        ordering_training_episode_count += 1
                        ordering_updates_this_scene += 1
                    ordering_update = ordering_agent.update(
                        observation=ordering_observation,
                        action_mask=ordering_action_mask,
                        action=decision.ordering_action_index,
                        reward=float(step_info["reward_ordering"]),
                    )
                    ordering_training_episode_count += 1
                    ordering_updates_this_scene += 1
                    phase_timings["ordering_update_s"] = time.monotonic() - ordering_update_started
                    policy_update_performed = True
                if train_grasp and run_episode_index % args.update_every == 0:
                    grasp_update_started = time.monotonic()
                    grasp_update = grasp_agent.update(
                        observation=grasp_observation,
                        raw_action=decision.grasp_diagnostics.get("raw_action", decision.grasp_action),
                        reward=float(step_info["reward_grasp"]),
                    )
                    grasp_training_episode_count += 1
                    grasp_updates_this_scene += 1
                    phase_timings["grasp_update_s"] = time.monotonic() - grasp_update_started
                    policy_update_performed = True
            if policy_update_performed:
                dirty_since_last_save = True

            environment_state.global_environment_episode_index += 1
            consecutive_infrastructure_failures = 0
            ordering_improved = bool(float(step_info["reward_ordering"]) > ordering_best_reward)
            grasp_improved = bool(float(step_info["reward_grasp"]) > grasp_best_reward)
            if ordering_improved:
                ordering_best_reward = float(step_info["reward_ordering"])
            if grasp_improved:
                grasp_best_reward = float(step_info["reward_grasp"])

            checkpoint_saved = False
            if run_episode_index % args.save_every == 0:
                checkpoint_started = time.monotonic()
                checkpoint_saved = save_controllers(
                    force=True,
                    ordering_improved=ordering_improved,
                    grasp_improved=grasp_improved,
                )
                phase_timings["checkpoint_save_s"] = time.monotonic() - checkpoint_started

            phase_timings["total_episode_s"] = time.monotonic() - episode_wall_started

            episode_payload = {
                "global_episode_index": environment_state.global_environment_episode_index,
                "global_environment_episode_index": environment_state.global_environment_episode_index,
                "run_episode_index": run_episode_index,
                "ordering_training_episode_count": ordering_training_episode_count,
                "grasp_training_episode_count": grasp_training_episode_count,
                "ordering_initialization": ordering_init.initialization,
                "grasp_initialization": grasp_init.initialization,
                "ordering_checkpoint_prefix": args.ordering_checkpoint_prefix,
                "grasp_checkpoint_prefix": args.grasp_checkpoint_prefix,
                "ordering_checkpoint_loaded": ordering_init.checkpoint_loaded,
                "grasp_checkpoint_loaded": grasp_init.checkpoint_loaded,
                "ordering_algorithm": OrderingRLAgent.algorithm_name,
                "grasp_algorithm": GraspRLAgent.algorithm_name,
                "spawned_tools": state["spawn_results"],
                "queried_tool_poses": state["tools"],
                "requested_tools": state["requested_tools"],
                "requested_tool_class": step_info.get("requested_tool_class"),
                "requested_tool_index": step_info.get("requested_tool_index"),
                "ordering_observation": ordering_observation.tolist(),
                "ordering_action_mask": ordering_action_mask.tolist(),
                "ordering_action": decision.ordering_action_index,
                "ordering_logits": decision.ordering_diagnostics.get("logits"),
                "ordering_probabilities": decision.ordering_diagnostics.get("probabilities"),
                "ordering_entropy": decision.ordering_diagnostics.get("entropy"),
                "selected_tool_name": step_info["selected_tool_name"],
                "selected_tool_pose": step_info["selected_tool_pose"],
                "selected_tool_class": step_info.get("selected_tool_class"),
                "selected_tool_index": step_info.get("selected_tool_index"),
                "correct_selection": step_info.get("correct_selection"),
                "class_mapping": step_info.get("class_mapping"),
                "grasp_observation": grasp_observation.tolist(),
                "grasp_action": decision.grasp_action,
                "raw_grasp_action": decision.grasp_diagnostics.get("raw_action"),
                "bounded_grasp_action": decision.grasp_diagnostics.get("bounded_action"),
                "action_mean": decision.grasp_diagnostics.get("action_mean"),
                "action_std": decision.grasp_diagnostics.get("action_std"),
                "action_saturation_flags": decision.grasp_diagnostics.get("action_saturation_flags"),
                "grasp_correction": decision.grasp_action[:4],
                "mapped_close_fraction": decision.grasp_action[4],
                "final_pickup_pose": step_info["final_pickup_pose"],
                "gripper_command_result": step_info.get("gripper_command_result"),
                "gripper_moved_detected": ((step_info.get("gripper_command_result") or {}).get("close_command_result") or {}).get("moved_detected"),
                "close_phase": ((step_info.get("gripper_command_result") or {}).get("close_command_result") or {}).get("phase_name"),
                "execution_success": step_info["execution_success"],
                "reach_success": step_info["reach_success"],
                "grasp_success": step_info["grasp_success"],
                "grasp_success_available": step_info["grasp_success_available"],
                "retrieval_success": step_info["retrieval_success"],
                "retrieval_success_available": step_info["retrieval_success_available"],
                "reward_ordering": step_info["reward_ordering"],
                "reward_grasp": step_info["reward_grasp"],
                "ordering_reward_breakdown": step_info.get("ordering_reward_breakdown"),
                "grasp_reward_breakdown": step_info.get("grasp_reward_breakdown"),
                "policy_update_performed": policy_update_performed,
                "checkpoint_saved": checkpoint_saved,
                "metrics": step_info["metrics"],
                "failure_reason": step_info["failure_reason"],
                "ordering_policy": "ordering_rl_online" if train_ordering else "ordering_first_valid_baseline",
                "grasp_policy": "grasp_rl_online" if train_grasp else "grasp_fixed_close_baseline",
                "ordering_update": ordering_update,
                "grasp_update": grasp_update,
                "ordering_updates_this_scene": ordering_updates_this_scene,
                "grasp_updates_this_scene": grasp_updates_this_scene,
                "cheap_ordering_samples_logged": [
                    {
                        **sample,
                        "observation": sample["observation"].tolist(),
                        "action_mask": sample["action_mask"].tolist(),
                    }
                    for sample in cheap_ordering_samples
                ],
                "cheap_ordering_update_results": cheap_update_results,
                "motion_bridge": step_info["motion_bridge"],
                "infrastructure_failure": step_info.get("infrastructure_failure", False),
                "infrastructure_failure_reason": step_info.get("infrastructure_failure_reason"),
                "infrastructure_traceback": None,
                "episode_recoverable": step_info.get("episode_recoverable", False),
                "gazebo_restarted": False,
                "consecutive_infrastructure_failures": consecutive_infrastructure_failures,
                "initial_pose_query_success": step_info.get("initial_pose_query_success", True),
                "final_pose_query_success": step_info.get("final_pose_query_success", True),
                "final_pose_query_error": step_info.get("final_pose_query_error"),
                "pose_query_attempts": step_info.get("pose_query_attempts"),
                "persistent_stack_reused": reset_metadata.get("persistent_stack_reused"),
                "scene_reset_success": reset_metadata.get("scene_reset_success"),
                "scene_reset_failed": reset_metadata.get("scene_reset_failed"),
                "fallback_relaunch_used": reset_metadata.get("fallback_relaunch_used"),
                "phase_timings": phase_timings,
            }
            episode_file = run_dir / f"episode_{environment_state.global_environment_episode_index:06d}.json"
            write_summary_json(episode_file, episode_payload)
            episode_records.append(episode_payload)
            last_episode_file = str(episode_file)
            last_error = None
            environment_state.latest_run_dir = str(run_dir)
            environment_state.last_completed_time = datetime.now().isoformat()
            write_environment_state(environment_state)
            write_progress(
                run_dir=run_dir,
                status="running",
                requested_run_episodes=args.episodes,
                completed_run_episodes=len(episode_records),
                environment_state=environment_state,
                ordering_training_episode_count=ordering_training_episode_count,
                grasp_training_episode_count=grasp_training_episode_count,
                episode_records=episode_records,
                consecutive_infrastructure_failures=consecutive_infrastructure_failures,
                last_checkpoint_time=last_checkpoint_time,
                last_episode_file=last_episode_file,
                last_error=last_error,
            )
            print(
                json.dumps(
                    {
                        "global_episode_index": environment_state.global_environment_episode_index,
                        "run_episode_index": run_episode_index,
                        "selected_tool_name": step_info["selected_tool_name"],
                        "execution_success": step_info["execution_success"],
                        "policy_update_performed": policy_update_performed,
                        "ordering_updates_this_scene": ordering_updates_this_scene,
                        "grasp_updates_this_scene": grasp_updates_this_scene,
                        "checkpoint_saved": checkpoint_saved,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        if stop_state.stop_requested and status == "running":
            status = "stopped_by_user"
    except Exception:
        status = "aborted_exception"
        last_error = traceback.format_exc()
        raise
    finally:
        if args.save_on_exit and dirty_since_last_save:
            save_controllers(force=True, ordering_improved=False, grasp_improved=False)
        base_env.close()
        restore_signal_handlers(previous_handlers)

    rows = [episode_row(record) for record in episode_records]
    write_episode_csv(run_dir / "gazebo_online_rl_metrics.csv", rows)
    if status == "running":
        status = "completed"
    summary = summarize(
        run_dir=run_dir,
        episode_records=episode_records,
        environment_state=environment_state,
        ordering_init=ordering_init,
        grasp_init=grasp_init,
        archive_dir=archive_dir,
        ordering_prefix=args.ordering_checkpoint_prefix,
        grasp_prefix=args.grasp_checkpoint_prefix,
        reset_mode=args.reset_mode,
        ordering_updates_per_scene=args.ordering_updates_per_scene,
        grasp_updates_per_scene=args.grasp_updates_per_scene,
        total_wall_time_s=time.monotonic() - run_started_at,
    )
    write_summary_json(run_dir / "gazebo_online_rl_summary.json", summary)
    write_summary_json(LATEST_ONLINE_SUMMARY, summary)
    write_progress(
        run_dir=run_dir,
        status=status,
        requested_run_episodes=args.episodes,
        completed_run_episodes=len(episode_records),
        environment_state=environment_state,
        ordering_training_episode_count=ordering_training_episode_count,
        grasp_training_episode_count=grasp_training_episode_count,
        episode_records=episode_records,
        consecutive_infrastructure_failures=consecutive_infrastructure_failures,
        last_checkpoint_time=last_checkpoint_time,
        last_episode_file=last_episode_file,
        last_error=last_error,
    )
    report_lines = [
        f"episodes_in_run={summary['episodes_in_run']}",
        f"global_environment_episode_index={summary['global_environment_episode_index']}",
        f"reset_mode={summary['reset_mode']}",
        f"ordering_updates_per_scene={summary['ordering_updates_per_scene']}",
        f"grasp_updates_per_scene={summary['grasp_updates_per_scene']}",
        f"success_count={summary['success_count']}",
        f"completion_rate={summary['completion_rate']}",
        f"correct_selection_rate={summary['correct_selection_rate']}",
        f"average_total_reward={summary['average_total_reward']}",
        f"average_joint_cost={summary['average_joint_cost']}",
        f"average_makespan={summary['average_makespan']}",
        f"average_latency_s={summary['average_latency_s']}",
        f"total_wall_time_s={summary['total_wall_time_s']}",
        f"average_wall_time_per_scene_s={summary['average_wall_time_per_scene_s']}",
        f"ordering_updates_per_hour={summary['ordering_updates_per_hour']}",
        f"grasp_updates_per_hour={summary['grasp_updates_per_hour']}",
        f"scene_reset_success_rate={summary['scene_reset_success_rate']}",
        f"fallback_relaunch_count={summary['fallback_relaunch_count']}",
        f"loaded_ordering_checkpoint={summary['loaded_ordering_checkpoint']}",
        f"loaded_grasp_checkpoint={summary['loaded_grasp_checkpoint']}",
        f"ordering_initialization={summary['ordering_initialization']}",
        f"grasp_initialization={summary['grasp_initialization']}",
        f"ordering_checkpoint_prefix={summary['ordering_checkpoint_prefix']}",
        f"grasp_checkpoint_prefix={summary['grasp_checkpoint_prefix']}",
    ]
    write_report_txt(run_dir / "gazebo_online_rl_report.md", [("Gazebo Online RL Report", report_lines)])
    print(f"run_dir={run_dir}")
    print(f"global_episode_index={environment_state.global_environment_episode_index}")
    print(f"latest_summary={LATEST_ONLINE_SUMMARY}")


if __name__ == "__main__":
    main()
