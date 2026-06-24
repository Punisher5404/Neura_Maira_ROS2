from __future__ import annotations

import argparse

from maira_tool_handover.rl.rl_config import DQN, LOG_DIR, POLICY_DIR, SB3_AVAILABLE, ensure_rl_dirs, make_missing_dependency_error, save_json
from maira_tool_handover.rl.task_order_env import MairaTaskOrderingEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--fixed-order", action="store_true")
    args = parser.parse_args()

    if not SB3_AVAILABLE:
        raise make_missing_dependency_error("stable_baselines3")

    ensure_rl_dirs()
    env = MairaTaskOrderingEnv(seed=args.seed, fixed_order=args.fixed_order)
    model = DQN("MlpPolicy", env, verbose=1, seed=args.seed, learning_starts=100)
    model.learn(total_timesteps=args.timesteps)
    latest_path = POLICY_DIR / "ordering_dqn_latest.zip"
    model.save(str(latest_path))
    save_json(
        LOG_DIR / "ordering_training_summary.json",
        {
            "algorithm": "DQN",
            "timesteps": args.timesteps,
            "seed": args.seed,
            "fixed_order": args.fixed_order,
            "latest_policy": str(latest_path),
        },
    )
    print(f"Saved ordering DQN policy to {latest_path}")


if __name__ == "__main__":
    main()

