from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from maira_tool_handover.rl.grasp_env import MairaGraspTuningEnv
from maira_tool_handover.rl.rl_config import POLICY_DIR, SAC, SB3_AVAILABLE


def load_policy(path: Path):
    if not SB3_AVAILABLE:
        return None
    if not path.exists():
        return None
    return SAC.load(str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--policy", type=str, default=str(POLICY_DIR / "grasp_sac_latest.zip"))
    parser.add_argument("--random-policy", action="store_true")
    args = parser.parse_args()

    env = MairaGraspTuningEnv(seed=101)
    model = None if args.random_policy else load_policy(Path(args.policy))

    rewards = []
    correction_magnitudes = []
    contact_successes = 0
    lift_successes = 0
    between_prongs_successes = 0
    failure_reasons = {}

    for episode_idx in range(args.episodes):
        obs, _ = env.reset(seed=1000 + episode_idx)
        done = False
        total_reward = 0.0
        while not done:
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        summary = info["summary"]
        rewards.append(total_reward)
        correction_magnitudes.append(summary.mean_correction)
        contact_successes += int(summary.contact)
        lift_successes += int(summary.mini_lift_success)
        between_prongs_successes += int(summary.between_prongs)
        failure_reasons[summary.failure_reason] = failure_reasons.get(summary.failure_reason, 0) + 1

    print(f"episodes={args.episodes}")
    print(f"policy={'random' if model is None else args.policy}")
    print(f"success_rate={lift_successes / args.episodes:.3f}")
    print(f"average_reward={statistics.fmean(rewards):.3f}")
    print(f"average_correction_magnitude={statistics.fmean(correction_magnitudes):.4f}")
    print(f"contact_success_rate={contact_successes / args.episodes:.3f}")
    print(f"mini_lift_success_rate={lift_successes / args.episodes:.3f}")
    print(f"between_prongs_rate={between_prongs_successes / args.episodes:.3f}")
    print(f"failure_reasons={failure_reasons}")
    print("TODO: connect reward signals to Gazebo contact, lift, and slip observations.")


if __name__ == "__main__":
    main()

