from __future__ import annotations

import argparse
from pathlib import Path

from maira_tool_handover.rl.grasp_env import MairaGraspTuningEnv
from maira_tool_handover.rl.rl_config import EvalCallback, LOG_DIR, POLICY_DIR, SB3_AVAILABLE, SAC, ensure_rl_dirs, make_missing_dependency_error, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if not SB3_AVAILABLE:
        raise make_missing_dependency_error("stable_baselines3")

    ensure_rl_dirs()
    env = MairaGraspTuningEnv(seed=args.seed)
    eval_env = MairaGraspTuningEnv(seed=args.seed + 1)
    best_path = str(POLICY_DIR)
    callback = EvalCallback(
        eval_env,
        best_model_save_path=best_path,
        log_path=str(LOG_DIR),
        eval_freq=max(500, args.timesteps // 5),
        deterministic=True,
        render=False,
    )
    model = SAC("MlpPolicy", env, verbose=1, learning_starts=100, seed=args.seed)
    model.learn(total_timesteps=args.timesteps, callback=callback)
    latest_path = POLICY_DIR / "grasp_sac_latest.zip"
    best_model_path = POLICY_DIR / "best_model.zip"
    model.save(str(latest_path))
    if best_model_path.exists():
        best_model_path.replace(POLICY_DIR / "grasp_sac_best.zip")

    save_json(
        LOG_DIR / "grasp_training_summary.json",
        {
            "timesteps": args.timesteps,
            "seed": args.seed,
            "latest_policy": str(latest_path),
            "best_policy": str(POLICY_DIR / "grasp_sac_best.zip"),
        },
    )
    print(f"Saved grasp SAC policy to {latest_path}")


if __name__ == "__main__":
    main()
