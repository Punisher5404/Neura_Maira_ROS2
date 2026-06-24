from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from maira_tool_handover.rl.baselines import (
    fixed_center_close_grasp_policy,
    fixed_user_order_policy,
    greedy_time_heuristic_policy,
    heuristic_alignment_grasp_policy,
    lowest_grasp_risk_first_policy,
    nearest_object_first_policy,
    random_grasp_policy,
    random_ordering_policy,
    weighted_heuristic_policy,
)
from maira_tool_handover.rl.evaluate_rl_vs_baselines import evaluate_grasp_policy, evaluate_ordering_policy
from maira_tool_handover.rl.evaluation_metrics import summarize_rows, write_episode_csv, write_report_txt, write_summary_json
from maira_tool_handover.rl.grasp_env import MairaGraspTuningEnv
from maira_tool_handover.rl.rl_config import LOG_DIR, POLICY_DIR, PPO, SAC, SB3_AVAILABLE, ensure_rl_dirs, make_missing_dependency_error
from maira_tool_handover.rl.task_order_env import MairaTaskOrderingEnv


ITERATION_ROOT = LOG_DIR / "iteration_runs"
LATEST_SUMMARY = ITERATION_ROOT / "latest_run_summary.json"
LATEST_METRICS = ITERATION_ROOT / "latest_metrics.csv"
KEEP_LATEST_NAMES = {"grasp_sac_latest.zip", "grasp_sac_best.zip", "ordering_ppo_latest.zip", "ordering_dqn_latest.zip"}
WORKSPACE_ROOT = Path("/home/zaryab_khan/maira_ws")


def _print(message: str):
    print(message, flush=True)


def ensure_iteration_dirs(run_dir: Path):
    ensure_rl_dirs()
    ITERATION_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "train", "evaluate", "train-and-evaluate"], default="train-and-evaluate")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--grasp-timesteps-per-iter", type=int, default=1000)
    parser.add_argument("--ordering-timesteps-per-iter", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--controllers", choices=["both", "grasp", "ordering"], default="both")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--background-safe", action="store_true")
    parser.add_argument("--no-gazebo", action="store_true")
    parser.add_argument("--gazebo-validate-every", type=int, default=0)
    parser.add_argument("--keep-last", type=int, default=0)
    parser.add_argument("--stop-on-gazebo-fail", action="store_true")
    return parser.parse_args()


def controllers_enabled(choice: str) -> tuple[bool, bool]:
    return choice in {"both", "grasp"}, choice in {"both", "ordering"}


def build_grasp_model(seed: int, timesteps: int, resume: bool):
    if not SB3_AVAILABLE:
        raise make_missing_dependency_error("stable_baselines3")
    env = MairaGraspTuningEnv(seed=seed)
    latest_path = POLICY_DIR / "grasp_sac_latest.zip"
    if resume and latest_path.exists():
        model = SAC.load(str(latest_path), env=env)
        _print(f"Loaded grasp checkpoint: {latest_path}")
    else:
        model = SAC("MlpPolicy", env, verbose=0, learning_starts=min(100, max(10, timesteps // 5)), seed=seed)
    return model, env


def build_ordering_model(seed: int, resume: bool):
    if not SB3_AVAILABLE:
        raise make_missing_dependency_error("stable_baselines3")
    env = MairaTaskOrderingEnv(seed=seed, fixed_order=False)
    latest_path = POLICY_DIR / "ordering_ppo_latest.zip"
    if resume and latest_path.exists():
        model = PPO.load(str(latest_path), env=env)
        _print(f"Loaded ordering checkpoint: {latest_path}")
    else:
        model = PPO("MlpPolicy", env, verbose=0, seed=seed)
    return model, env


def train_grasp_iteration(iteration: int, timesteps: int, seed: int, resume: bool, save_checkpoint: bool):
    model, env = build_grasp_model(seed, timesteps, resume)
    model.learn(total_timesteps=timesteps, reset_num_timesteps=False)
    latest_path = POLICY_DIR / "grasp_sac_latest.zip"
    model.save(str(latest_path))
    iter_path = None
    if save_checkpoint:
        iter_path = POLICY_DIR / f"grasp_sac_iter_{iteration:04d}.zip"
        model.save(str(iter_path))
    env.close()
    return {"latest_policy": str(latest_path), "iteration_policy": str(iter_path) if iter_path else None, "timesteps": timesteps}


def train_ordering_iteration(iteration: int, timesteps: int, seed: int, resume: bool, save_checkpoint: bool):
    model, env = build_ordering_model(seed, resume)
    model.learn(total_timesteps=timesteps, reset_num_timesteps=False)
    latest_path = POLICY_DIR / "ordering_ppo_latest.zip"
    model.save(str(latest_path))
    iter_path = None
    if save_checkpoint:
        iter_path = POLICY_DIR / f"ordering_ppo_iter_{iteration:04d}.zip"
        model.save(str(iter_path))
    env.close()
    return {"latest_policy": str(latest_path), "iteration_policy": str(iter_path) if iter_path else None, "timesteps": timesteps}


def maybe_prune(prefix: str, keep_last: int):
    if keep_last <= 0:
        return []
    candidates = sorted(POLICY_DIR.glob(f"{prefix}_iter_*.zip"))
    removable = candidates[:-keep_last]
    removed = []
    for path in removable:
        if path.name in KEEP_LATEST_NAMES:
            continue
        path.unlink(missing_ok=True)
        removed.append(str(path))
    return removed


def evaluate_all(eval_episodes: int):
    grasp_rows = {}
    ordering_rows = {}

    grasp_rows["grasp_random"] = evaluate_grasp_policy("grasp_random", lambda env, obs: random_grasp_policy(env), eval_episodes)
    grasp_rows["grasp_fixed_center"] = evaluate_grasp_policy("grasp_fixed_center", lambda env, obs: fixed_center_close_grasp_policy(env), eval_episodes)
    grasp_rows["grasp_heuristic_alignment"] = evaluate_grasp_policy("grasp_heuristic_alignment", lambda env, obs: heuristic_alignment_grasp_policy(env), eval_episodes)
    grasp_model_path = POLICY_DIR / "grasp_sac_latest.zip"
    if SB3_AVAILABLE and grasp_model_path.exists():
        model = SAC.load(str(grasp_model_path))
        grasp_rows["grasp_rl"] = evaluate_grasp_policy("grasp_rl", lambda env, obs: model.predict(obs, deterministic=True)[0], eval_episodes)

    fixed_order = False
    ordering_rows["ordering_random"] = evaluate_ordering_policy("ordering_random", lambda env, obs: random_ordering_policy(env), eval_episodes, fixed_order)
    ordering_rows["ordering_fixed_order"] = evaluate_ordering_policy("ordering_fixed_order", lambda env, obs: fixed_user_order_policy(env), eval_episodes, fixed_order)
    ordering_rows["ordering_nearest"] = evaluate_ordering_policy("ordering_nearest", lambda env, obs: nearest_object_first_policy(env), eval_episodes, fixed_order)
    ordering_rows["ordering_lowest_risk"] = evaluate_ordering_policy("ordering_lowest_risk", lambda env, obs: lowest_grasp_risk_first_policy(env), eval_episodes, fixed_order)
    ordering_rows["ordering_weighted"] = evaluate_ordering_policy("ordering_weighted", lambda env, obs: weighted_heuristic_policy(env), eval_episodes, fixed_order)
    ordering_rows["ordering_greedy_time"] = evaluate_ordering_policy("ordering_greedy_time", lambda env, obs: greedy_time_heuristic_policy(env), eval_episodes, fixed_order)
    ordering_model_path = POLICY_DIR / "ordering_ppo_latest.zip"
    if SB3_AVAILABLE and ordering_model_path.exists():
        model = PPO.load(str(ordering_model_path))
        ordering_rows["ordering_rl"] = evaluate_ordering_policy("ordering_rl", lambda env, obs: int(model.predict(obs, deterministic=True)[0]), eval_episodes, fixed_order)

    summaries = {name: summarize_rows(rows) for name, rows in {**grasp_rows, **ordering_rows}.items()}
    return grasp_rows, ordering_rows, summaries


def improvement_against(summaries: dict[str, dict[str, float]], rl_name: str, baseline_names: list[str], metric: str, higher_is_better: bool) -> dict[str, Any]:
    rl_summary = summaries.get(rl_name)
    if not rl_summary:
        return {"available": False}
    rl_value = float(rl_summary.get(metric, 0.0))
    baseline_values = {name: float(summaries.get(name, {}).get(metric, 0.0)) for name in baseline_names if name in summaries}
    if not baseline_values:
        return {"available": False}
    best_name, best_value = max(baseline_values.items(), key=lambda item: item[1]) if higher_is_better else min(baseline_values.items(), key=lambda item: item[1])
    random_value = baseline_values.get(baseline_names[0], 0.0) if baseline_names else 0.0
    return {
        "available": True,
        "rl_value": rl_value,
        "random_baseline_value": random_value,
        "best_baseline_name": best_name,
        "best_baseline_value": best_value,
        "improvement_over_random": rl_value - random_value if higher_is_better else random_value - rl_value,
        "gap_to_best_heuristic": rl_value - best_value if higher_is_better else best_value - rl_value,
    }


def write_iteration_outputs(run_dir: Path, iteration: int, summaries: dict[str, dict[str, float]], all_rows: list[dict[str, Any]], payload: dict[str, Any]):
    summary_path = run_dir / f"iteration_{iteration:04d}_summary.json"
    metrics_path = run_dir / f"iteration_{iteration:04d}_metrics.csv"
    report_path = run_dir / f"iteration_{iteration:04d}_report.txt"
    write_summary_json(summary_path, payload)
    write_episode_csv(metrics_path, all_rows)

    lines = [
        f"iteration={iteration}",
        f"controllers={payload['controllers']}",
        f"mode={payload['mode']}",
        f"eval_episodes={payload['eval_episodes']}",
        f"grasp_rl_completion_rate={summaries.get('grasp_rl', {}).get('completion_rate')}",
        f"ordering_rl_completion_rate={summaries.get('ordering_rl', {}).get('completion_rate')}",
        f"grasp_vs_random={json.dumps(payload.get('grasp_comparison', {}), sort_keys=True)}",
        f"ordering_vs_random={json.dumps(payload.get('ordering_comparison', {}), sort_keys=True)}",
        f"gazebo_validation={json.dumps(payload.get('gazebo_validation', {}), sort_keys=True)}",
    ]
    write_report_txt(report_path, [("Iteration Report", lines)])
    write_summary_json(LATEST_SUMMARY, payload)
    write_episode_csv(LATEST_METRICS, all_rows)
    return summary_path, metrics_path, report_path


def maybe_run_gazebo_validation(iteration: int, run_dir: Path, enabled: bool, stop_on_fail: bool):
    if not enabled:
        return {"attempted": False}
    output_path = run_dir / f"gazebo_iteration_{iteration:04d}.json"
    command = (
        "cd /home/zaryab_khan/maira_ws && "
        "PYTHONPATH=src/maira_tool_handover .venv/bin/python -m "
        "maira_tool_handover.rl.evaluate_gazebo_motion_metrics --parse-latest --save-json --save-csv"
    )
    result = subprocess.run(["bash", "-lc", command], capture_output=True, text=True)
    status = {
        "attempted": True,
        "returncode": result.returncode,
        "stdout": result.stdout[-4000:],
        "stderr": result.stderr[-4000:],
    }
    if result.returncode == 0:
        source = LOG_DIR / "gazebo_motion_metrics_summary.json"
        if source.exists():
            shutil.copyfile(source, output_path)
        status["saved_json"] = str(output_path) if output_path.exists() else None
    elif stop_on_fail:
        raise RuntimeError(f"Gazebo validation failed at iteration {iteration}: {result.stderr}")
    return status


def latest_iteration_metrics_path(run_dir: Path, iteration: int) -> Path:
    return run_dir / f"iteration_{iteration:04d}_metrics.csv"


def choose_run_dir(resume: bool) -> Path:
    ensure_rl_dirs()
    ITERATION_ROOT.mkdir(parents=True, exist_ok=True)
    marker = ITERATION_ROOT / "active_run_path.txt"
    if resume and marker.exists():
        candidate = Path(marker.read_text(encoding="utf-8").strip())
        if candidate.exists():
            return candidate
    run_dir = ITERATION_ROOT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(str(run_dir), encoding="utf-8")
    return run_dir


def main():
    args = parse_args()
    if not SB3_AVAILABLE:
        raise make_missing_dependency_error("stable_baselines3")

    if args.mode == "smoke":
        args.mode = "train-and-evaluate"
        args.iterations = min(args.iterations, 5)
        args.grasp_timesteps_per_iter = min(args.grasp_timesteps_per_iter, 500)
        args.ordering_timesteps_per_iter = min(args.ordering_timesteps_per_iter, 500)
        args.eval_episodes = min(args.eval_episodes, 10)

    grasp_enabled, ordering_enabled = controllers_enabled(args.controllers)
    run_dir = choose_run_dir(args.resume)
    ensure_iteration_dirs(run_dir)
    run_state = {
        "started_at": datetime.now().isoformat(),
        "mode": args.mode,
        "controllers": args.controllers,
        "iterations_requested": args.iterations,
        "background_safe": args.background_safe,
        "no_gazebo": args.no_gazebo,
        "run_dir": str(run_dir),
        "completed_iterations": 0,
        "failures": [],
    }

    for iteration in range(1, args.iterations + 1):
        _print(f"[run_rl_iterations] iteration {iteration}/{args.iterations} start")
        iteration_seed = args.seed + iteration
        iteration_payload: dict[str, Any] = {
            "iteration": iteration,
            "mode": args.mode,
            "controllers": args.controllers,
            "eval_episodes": args.eval_episodes,
            "seed": iteration_seed,
            "train": {},
            "summaries": {},
            "grasp_comparison": {},
            "ordering_comparison": {},
            "gazebo_validation": {"attempted": False},
            "status": "running",
        }
        all_rows: list[dict[str, Any]] = []
        try:
            save_due = iteration % max(1, args.save_every) == 0
            if args.mode in {"train", "train-and-evaluate"}:
                if grasp_enabled:
                    iteration_payload["train"]["grasp"] = train_grasp_iteration(
                        iteration,
                        args.grasp_timesteps_per_iter,
                        iteration_seed,
                        args.resume or iteration > 1,
                        save_due,
                    )
                    iteration_payload["train"]["grasp"]["pruned"] = maybe_prune("grasp_sac", args.keep_last)
                if ordering_enabled:
                    iteration_payload["train"]["ordering"] = train_ordering_iteration(
                        iteration,
                        args.ordering_timesteps_per_iter,
                        iteration_seed + 1000,
                        args.resume or iteration > 1,
                        save_due,
                    )
                    iteration_payload["train"]["ordering"]["pruned"] = maybe_prune("ordering_ppo", args.keep_last)

            evaluation_due = args.mode in {"evaluate", "train-and-evaluate"} and iteration % max(1, args.eval_every) == 0
            if evaluation_due:
                grasp_rows, ordering_rows, summaries = evaluate_all(args.eval_episodes)
                all_rows = [row for rows in {**grasp_rows, **ordering_rows}.values() for row in rows]
                iteration_payload["summaries"] = summaries
                iteration_payload["grasp_comparison"] = improvement_against(
                    summaries,
                    "grasp_rl",
                    ["grasp_random", "grasp_fixed_center", "grasp_heuristic_alignment"],
                    "completion_rate",
                    True,
                )
                iteration_payload["ordering_comparison"] = improvement_against(
                    summaries,
                    "ordering_rl",
                    ["ordering_random", "ordering_fixed_order", "ordering_nearest", "ordering_lowest_risk", "ordering_weighted", "ordering_greedy_time"],
                    "completion_rate",
                    True,
                )

            if (not args.no_gazebo) and args.gazebo_validate_every > 0 and iteration % args.gazebo_validate_every == 0:
                iteration_payload["gazebo_validation"] = maybe_run_gazebo_validation(iteration, run_dir, True, args.stop_on_gazebo_fail)

            iteration_payload["status"] = "completed"
            summaries = iteration_payload["summaries"]
            summary_path, metrics_path, report_path = write_iteration_outputs(run_dir, iteration, summaries, all_rows, iteration_payload)
            run_state["completed_iterations"] = iteration
            run_state["latest_iteration_summary"] = str(summary_path)
            run_state["latest_iteration_metrics"] = str(metrics_path)
            run_state["latest_iteration_report"] = str(report_path)
            write_summary_json(run_dir / "run_state.json", run_state)
            _print(f"[run_rl_iterations] iteration {iteration} complete")
        except Exception as exc:
            iteration_payload["status"] = "failed"
            iteration_payload["error"] = repr(exc)
            write_summary_json(run_dir / f"iteration_{iteration:04d}_failed.json", iteration_payload)
            run_state["failures"].append({"iteration": iteration, "error": repr(exc)})
            write_summary_json(run_dir / "run_state.json", run_state)
            _print(f"[run_rl_iterations] iteration {iteration} failed: {exc}")
            raise
        sys.stdout.flush()
        time.sleep(0.05)

    final_payload = {
        "status": "complete",
        "completed_iterations": run_state["completed_iterations"],
        "run_dir": str(run_dir),
        "latest_run_summary": str(LATEST_SUMMARY),
        "latest_metrics_csv": str(LATEST_METRICS),
    }
    write_summary_json(run_dir / "final_run_summary.json", final_payload)
    _print(json.dumps(final_payload, sort_keys=True))


if __name__ == "__main__":
    main()
