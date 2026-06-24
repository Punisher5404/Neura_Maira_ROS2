from __future__ import annotations

import argparse
from pathlib import Path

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
from maira_tool_handover.rl.evaluation_metrics import (
    make_episode_row,
    markdown_table,
    maybe_plot,
    summarize_rows,
    write_episode_csv,
    write_report_txt,
    write_summary_json,
)
from maira_tool_handover.rl.grasp_env import MairaGraspTuningEnv
from maira_tool_handover.rl.rl_config import LOG_DIR, POLICY_DIR, PPO, SAC, SB3_AVAILABLE, ensure_rl_dirs
from maira_tool_handover.rl.task_order_env import MairaTaskOrderingEnv


def load_sac(path: Path):
    if not SB3_AVAILABLE or not path.exists():
        return None
    return SAC.load(str(path))


def load_ppo(path: Path):
    if not SB3_AVAILABLE or not path.exists():
        return None
    return PPO.load(str(path))


def evaluate_grasp_policy(name, selector, episodes):
    rows = []
    for episode_index in range(episodes):
        env = MairaGraspTuningEnv(seed=3000 + episode_index)
        obs, _ = env.reset(seed=3000 + episode_index)
        done = False
        last_info = {}
        total_reward = 0.0
        while not done:
            action = selector(env, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            last_info = info
        summary = last_info["summary"]
        rows.append(
            make_episode_row(
                name,
                episode_index,
                {
                    "completion_rate": 1.0 if summary.success else 0.0,
                    "average_reward": total_reward,
                    "joint_cost": summary.joint_cost_proxy,
                    "joint_cost_squared": summary.joint_cost_squared_proxy,
                    "makespan": summary.makespan_proxy,
                    "path_length": summary.path_length_proxy,
                    "task_completion_time": summary.makespan_proxy,
                    "average_time_per_object": summary.makespan_proxy,
                    "force_proxy": summary.force_proxy,
                    "peak_force_proxy": summary.peak_force_proxy,
                    "average_force_proxy": summary.average_force_proxy,
                    "sequencing_accuracy": 1.0,
                    "tracking_error": summary.tracking_error_proxy,
                    "smoothness": summary.smoothness_proxy,
                    "latency_ms": summary.latency_ms,
                    "retry_count": 0.0 if summary.success else 1.0,
                    "reward_efficiency_per_second": total_reward / max(summary.makespan_proxy, 1e-6),
                    "reward_efficiency_per_meter": total_reward / max(summary.path_length_proxy, 1e-6),
                    "reward_efficiency_per_joint_cost": total_reward / max(summary.joint_cost_proxy, 1e-6),
                    "ambiguity_success_rate": 0.0,
                    "order_violation_count": 0.0,
                    "success_rate": 1.0 if summary.success else 0.0,
                    "dropped_count": 1.0 if summary.fell else 0.0,
                    "blocked_count": 0.0,
                },
            )
        )
    return rows


def evaluate_ordering_policy(name, selector, episodes, fixed_order):
    rows = []
    for episode_index in range(episodes):
        env = MairaTaskOrderingEnv(
            fixed_order=fixed_order,
            requested_objects=["hammer", "screwdriver", "screw"],
            seed=4000 + episode_index,
        )
        obs, _ = env.reset(seed=4000 + episode_index)
        done = False
        last_info = {}
        total_reward = 0.0
        while not done:
            action = selector(env, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            last_info = info
        summary = last_info["summary"]
        rows.append(
            make_episode_row(
                name,
                episode_index,
                {
                    "completion_rate": summary.completion_rate,
                    "average_reward": total_reward,
                    "joint_cost": summary.joint_cost_proxy,
                    "joint_cost_squared": summary.joint_cost_squared_proxy,
                    "makespan": summary.makespan_proxy,
                    "path_length": summary.path_length_proxy,
                    "task_completion_time": summary.makespan_proxy,
                    "average_time_per_object": summary.makespan_proxy / max(1.0, len(env.requested_objects)),
                    "force_proxy": summary.force_proxy,
                    "peak_force_proxy": summary.force_proxy,
                    "average_force_proxy": summary.force_proxy / max(1.0, summary.steps),
                    "sequencing_accuracy": summary.sequencing_accuracy,
                    "tracking_error": summary.tracking_error_proxy,
                    "smoothness": summary.smoothness_proxy,
                    "latency_ms": summary.latency_ms,
                    "retry_count": summary.retries,
                    "reward_efficiency_per_second": total_reward / max(summary.makespan_proxy, 1e-6),
                    "reward_efficiency_per_meter": total_reward / max(summary.path_length_proxy, 1e-6),
                    "reward_efficiency_per_joint_cost": total_reward / max(summary.joint_cost_proxy, 1e-6),
                    "ambiguity_success_rate": 1.0 if summary.ambiguity_success else 0.0,
                    "order_violation_count": summary.order_violations,
                    "success_rate": 1.0 if summary.completed_all else 0.0,
                    "dropped_count": 1.0 if last_info.get("dropped", False) else 0.0,
                    "blocked_count": 1.0 if last_info.get("blocked", False) else 0.0,
                },
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--fixed-order", action="store_true")
    parser.add_argument("--unordered", action="store_true")
    parser.add_argument("--use-rl", action="store_true")
    parser.add_argument("--random-policy", action="store_true")
    parser.add_argument("--save-json", action="store_true")
    parser.add_argument("--save-csv", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    ensure_rl_dirs()
    fixed_order = True if args.fixed_order else False
    if args.unordered:
        fixed_order = False

    grasp_model = None if args.random_policy else load_sac(POLICY_DIR / "grasp_sac_latest.zip")
    ordering_model = None if args.random_policy else load_ppo(POLICY_DIR / "ordering_ppo_latest.zip")

    policy_rows = {}
    policy_rows["grasp_random"] = evaluate_grasp_policy("grasp_random", lambda env, obs: random_grasp_policy(env), args.episodes)
    policy_rows["grasp_fixed_center"] = evaluate_grasp_policy("grasp_fixed_center", lambda env, obs: fixed_center_close_grasp_policy(env), args.episodes)
    policy_rows["grasp_heuristic_alignment"] = evaluate_grasp_policy("grasp_heuristic_alignment", lambda env, obs: heuristic_alignment_grasp_policy(env), args.episodes)
    if grasp_model is not None:
        policy_rows["grasp_rl"] = evaluate_grasp_policy("grasp_rl", lambda env, obs: grasp_model.predict(obs, deterministic=True)[0], args.episodes)

    policy_rows["ordering_random"] = evaluate_ordering_policy("ordering_random", lambda env, obs: random_ordering_policy(env), args.episodes, fixed_order)
    policy_rows["ordering_fixed_order"] = evaluate_ordering_policy("ordering_fixed_order", lambda env, obs: fixed_user_order_policy(env), args.episodes, fixed_order)
    policy_rows["ordering_nearest"] = evaluate_ordering_policy("ordering_nearest", lambda env, obs: nearest_object_first_policy(env), args.episodes, fixed_order)
    policy_rows["ordering_lowest_risk"] = evaluate_ordering_policy("ordering_lowest_risk", lambda env, obs: lowest_grasp_risk_first_policy(env), args.episodes, fixed_order)
    policy_rows["ordering_weighted"] = evaluate_ordering_policy("ordering_weighted", lambda env, obs: weighted_heuristic_policy(env), args.episodes, fixed_order)
    policy_rows["ordering_greedy_time"] = evaluate_ordering_policy("ordering_greedy_time", lambda env, obs: greedy_time_heuristic_policy(env), args.episodes, fixed_order)
    if ordering_model is not None:
        policy_rows["ordering_rl"] = evaluate_ordering_policy("ordering_rl", lambda env, obs: int(ordering_model.predict(obs, deterministic=True)[0]), args.episodes, fixed_order)

    summaries = {name: summarize_rows(rows) for name, rows in policy_rows.items()}
    all_rows = [row for rows in policy_rows.values() for row in rows]

    summary_json = LOG_DIR / "rl_vs_baselines_summary.json"
    episodes_csv = LOG_DIR / "rl_vs_baselines_episodes.csv"
    report_txt = LOG_DIR / "rl_vs_baselines_report.txt"
    plot_dir = LOG_DIR / "rl_vs_baselines_plots"
    report_md = LOG_DIR / "rl_comparison_report.md"

    if args.save_json:
        write_summary_json(summary_json, {"fixed_order": fixed_order, "episodes": args.episodes, "summaries": summaries})
    if args.save_csv:
        write_episode_csv(episodes_csv, all_rows)
    plot_generated = maybe_plot(plot_dir, summaries) if args.plot else False

    headers = [
        "policy",
        "completion_rate",
        "average_reward",
        "joint_cost",
        "makespan",
        "path_length",
        "tracking_error",
        "smoothness",
        "force_proxy",
        "latency_ms",
        "sequencing_accuracy",
    ]
    table_rows = []
    for name, values in summaries.items():
        table_rows.append(
            {
                "policy": name,
                "completion_rate": f"{values.get('completion_rate', 0.0):.3f}",
                "average_reward": f"{values.get('average_reward', 0.0):.3f}",
                "joint_cost": f"{values.get('joint_cost', 0.0):.3f}",
                "makespan": f"{values.get('makespan', 0.0):.3f}",
                "path_length": f"{values.get('path_length', 0.0):.3f}",
                "tracking_error": f"{values.get('tracking_error', 0.0):.3f}",
                "smoothness": f"{values.get('smoothness', 0.0):.3f}",
                "force_proxy": f"{values.get('force_proxy', 0.0):.3f}",
                "latency_ms": f"{values.get('latency_ms', 0.0):.3f}",
                "sequencing_accuracy": f"{values.get('sequencing_accuracy', 0.0):.3f}",
            }
        )

    write_report_txt(
        report_txt,
        [
            ("RL vs Baselines Summary", [f"episodes={args.episodes}", f"fixed_order={fixed_order}", f"plot_generated={plot_generated}"]),
            ("Comparison Table", markdown_table(headers, table_rows).splitlines()),
        ],
    )
    report_md.write_text(
        "# RL Comparison Report\n\n"
        f"- surrogate_only: yes\n"
        f"- episodes: {args.episodes}\n"
        f"- fixed_order: {fixed_order}\n\n"
        "## Comparison\n\n"
        + markdown_table(headers, table_rows)
        + "\n\n## Interpretation\n\n"
        "- Results here are surrogate simulation only.\n"
        "- RL does not replace MoveIt; it only scores against surrogate decision and grasp baselines.\n"
        "- If RL trails a heuristic baseline, the reward and state design still need tuning.\n"
    )

    print(f"episodes={args.episodes}")
    print(f"fixed_order={fixed_order}")
    print(f"summaries={summaries}")
    print(f"summary_json={summary_json if args.save_json else 'not_saved'}")
    print(f"episodes_csv={episodes_csv if args.save_csv else 'not_saved'}")
    print(f"report_txt={report_txt}")
    print(f"report_md={report_md}")
    print(f"plots={plot_dir if plot_generated else 'not_generated'}")


if __name__ == "__main__":
    main()
