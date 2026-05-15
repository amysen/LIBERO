#!/usr/bin/env python
"""
Evaluate a trained CompoSuite policy.

Usage:
    python scripts/eval_composuite.py --model-path ./composuite_ppo/final_model
"""

import numpy as np
from stable_baselines3 import PPO

from train_composuite_sb3 import CompoSuiteGymWrapper


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--benchmark", type=str, default="composuite_pickplace")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--deterministic", action="store_true", default=True)
    args = parser.parse_args()

    # Load model
    print(f"Loading model from: {args.model_path}")
    model = PPO.load(args.model_path)

    # Create environment
    env = CompoSuiteGymWrapper(
        benchmark_name=args.benchmark,
        task_id=args.task_id,
        use_shaped_reward=True,
        render_mode="human" if args.render else None,
    )

    # Evaluate
    successes = []
    rewards = []

    for ep in range(args.n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=args.deterministic)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward

            if args.render:
                env.render()

        success = info.get("success", False)
        successes.append(success)
        rewards.append(episode_reward)

        print(f"Episode {ep + 1}: reward={episode_reward:.2f}, success={success}")

    print(f"\n=== Results over {args.n_episodes} episodes ===")
    print(f"Success rate: {np.mean(successes) * 100:.1f}%")
    print(f"Mean reward: {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")

    env.close()


if __name__ == "__main__":
    main()
