from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np

from maira_tool_handover.rl.rl_config import ACTION_SKIP, OBJECT_TYPES, POLICY_DIR, PPO, SB3_AVAILABLE
from maira_tool_handover.rl.task_order_env import MairaTaskOrderingEnv


def select_nearest(env: MairaTaskOrderingEnv):
    candidates = [idx for idx in range(len(OBJECT_TYPES)) if env.remaining[idx] > 0.5]
    if not candidates:
        return ACTION_SKIP
    return min(candidates, key=lambda idx: float(np.linalg.norm(env.object_xy[idx] - env.robot_xy)))


def select_lowest_risk(env: MairaTaskOrderingEnv):
    candidates = [idx for idx in range(len(OBJECT_TYPES)) if env.remaining[idx] > 0.5]
    if not candidates:
        return ACTION_SKIP
    return min(candidates, key=lambda idx: float(env.difficulty[idx] + env.risk[idx]))


def select_weighted(env: MairaTaskOrderingEnv):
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


def select_fixed_order(env: MairaTaskOrderingEnv):
    for name in env.requested_objects:
        idx = OBJECT_TYPES.index(name)
        if env.remaining[idx] > 0.5:
            return idx
    return ACTION_SKIP


def load_policy(path: Path):
    if not SB3_AVAILABLE or not path.exists():
        return None
    return PPO.load(str(path))


def run_policy(env_factory, episodes, action_selector):
    rewards = []
    distances = []
    failures = []
    retries = []
    lengths = []
    order_violations = []
    completions = []
    for episode_idx in range(episodes):
        env = env_factory()
        obs, _ = env.reset(seed=2000 + episode_idx)
        total_reward = 0.0
        done = False
        last_info = {}
        while not done:
            action = action_selector(env, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            last_info = info
        summary = last_info["summary"]
        rewards.append(total_reward)
        distances.append(summary.total_distance)
        failures.append(summary.failures)
        retries.append(summary.retries)
        lengths.append(summary.steps)
        order_violations.append(summary.order_violations)
        completions.append(summary.completed_all)
    return {
        "completion_rate": float(np.mean(completions)),
        "average_total_reward": float(statistics.fmean(rewards)),
        "average_path_distance": float(statistics.fmean(distances)),
        "average_failures": float(statistics.fmean(failures)),
        "average_retries": float(statistics.fmean(retries)),
        "average_episode_length": float(statistics.fmean(lengths)),
        "order_violation_count": int(sum(order_violations)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--policy", type=str, default=str(POLICY_DIR / "ordering_ppo_latest.zip"))
    parser.add_argument("--random-policy", action="store_true")
    parser.add_argument("--fixed-order", action="store_true")
    args = parser.parse_args()

    def env_factory():
        return MairaTaskOrderingEnv(fixed_order=args.fixed_order, requested_objects=["hammer", "screwdriver", "screw"], seed=21)

    model = None if args.random_policy else load_policy(Path(args.policy))
    policy_results = run_policy(
        env_factory,
        args.episodes,
        lambda env, obs: env.action_space.sample() if model is None else int(model.predict(obs, deterministic=True)[0]),
    )
    fixed_results = run_policy(env_factory, args.episodes, lambda env, obs: select_fixed_order(env))
    nearest_results = run_policy(env_factory, args.episodes, lambda env, obs: select_nearest(env))
    lowest_risk_results = run_policy(env_factory, args.episodes, lambda env, obs: select_lowest_risk(env))
    weighted_results = run_policy(env_factory, args.episodes, lambda env, obs: select_weighted(env))

    print(f"episodes={args.episodes}")
    print(f"policy={'random' if model is None else args.policy}")
    print(f"policy_results={policy_results}")
    print(f"given_order_baseline={fixed_results}")
    print(f"nearest_object_first={nearest_results}")
    print(f"lowest_grasp_risk_first={lowest_risk_results}")
    print(f"weighted_heuristic={weighted_results}")
    print("TODO: replace surrogate travel and success models with MoveIt/Gazebo execution feedback.")


if __name__ == "__main__":
    main()

