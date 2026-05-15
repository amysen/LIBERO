#!/usr/bin/env python
"""
Multi-task training for CompoSuite with compositional generalization evaluation.

This script trains a single policy on multiple tasks and evaluates:
1. Training performance (on seen tasks)
2. Zero-shot generalization (on held-out tasks)

Usage:
    # Train on all tasks
    python scripts/train_composuite_multitask.py

    # Train with wandb logging
    python scripts/train_composuite_multitask.py --wandb --wandb-project composuite

    # Train with restricted split (hold out 'push' objective)
    python scripts/train_composuite_multitask.py --split restricted --restrict-axis objective --restrict-element push

    # Compare against single-task baseline
    python scripts/train_composuite_multitask.py --baseline single-task

Requirements:
    pip install stable-baselines3 gymnasium pandas wandb
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict
from collections import defaultdict

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

from libero.libero.benchmark import get_benchmark
from libero.libero.benchmark.composuite_benchmark import (
    CompoSuiteBenchmark,
    get_uniform_train_test_split,
    get_restricted_split,
)


class MultiTaskCompoSuiteEnv(gym.Env):
    """
    Multi-task environment that samples from multiple CompoSuite tasks.

    Each reset samples a new task from the training set.
    The task descriptor tells the policy which task it's solving.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        benchmark_name: str = "composuite_full",
        task_ids: List[int] = None,
        use_shaped_reward: bool = True,
        render_mode: str = None,
    ):
        super().__init__()

        self.render_mode = render_mode
        self.use_shaped_reward = use_shaped_reward

        # Get benchmark and tasks
        self.benchmark = get_benchmark(benchmark_name)()
        self.task_ids = task_ids if task_ids is not None else list(range(self.benchmark.n_tasks))

        # Create first environment to get observation/action spaces
        self._current_task_id = self.task_ids[0]
        self._env = self._create_env(self._current_task_id)

        # Get observation space from first env
        obs = self._env.reset()
        self._obs_keys = [
            "robot0_joint_pos",
            "robot0_joint_vel",
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
            "object_pos",
            "object_quat",
            "object_to_eef_pos",
            "goal_pos",
            "object_to_goal_pos",
            "task_descriptor",
        ]

        obs_dim = sum(obs[k].shape[0] for k in self._obs_keys if k in obs)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self._env.action_dim,), dtype=np.float32
        )

        # Track statistics per task
        self.task_episode_rewards = defaultdict(list)
        self.task_successes = defaultdict(list)

    def _create_env(self, task_id: int):
        """Create environment for a specific task."""
        return self.benchmark.get_task_env(
            task_id,
            use_shaped_reward=self.use_shaped_reward,
            has_renderer=self.render_mode == "human",
            has_offscreen_renderer=False,
            use_camera_obs=False,
        )

    def _flatten_obs(self, obs):
        return np.concatenate(
            [obs[k].flatten() for k in self._obs_keys if k in obs]
        ).astype(np.float32)

    def reset(self, seed=None, options=None):
        # Sample a new task
        self._current_task_id = np.random.choice(self.task_ids)

        # Close old env and create new one
        if hasattr(self, '_env') and self._env is not None:
            self._env.close()
        self._env = self._create_env(self._current_task_id)

        if seed is not None:
            self._env.seed(seed)

        self._episode_reward = 0
        obs = self._env.reset()
        return self._flatten_obs(obs), {"task_id": self._current_task_id}

    def step(self, action):
        obs, reward, done, info = self._env.step(action)
        self._episode_reward += reward

        if done:
            # Record statistics
            self.task_episode_rewards[self._current_task_id].append(self._episode_reward)
            self.task_successes[self._current_task_id].append(info.get("success", False))

        info["task_id"] = self._current_task_id
        return self._flatten_obs(obs), reward, done, False, info

    def render(self):
        if self.render_mode == "human":
            self._env.render()

    def close(self):
        if hasattr(self, '_env') and self._env is not None:
            self._env.close()

    def get_task_stats(self) -> Dict:
        """Get per-task statistics."""
        stats = {}
        for task_id in self.task_ids:
            rewards = self.task_episode_rewards[task_id]
            successes = self.task_successes[task_id]
            stats[task_id] = {
                "task_name": self.benchmark.get_task(task_id).name,
                "episodes": len(rewards),
                "mean_reward": np.mean(rewards) if rewards else 0,
                "success_rate": np.mean(successes) if successes else 0,
            }
        return stats


class MultiTaskEvalCallback(BaseCallback):
    """Callback for evaluating on both train and test tasks."""

    def __init__(
        self,
        benchmark: CompoSuiteBenchmark,
        train_task_ids: List[int],
        test_task_ids: List[int],
        eval_freq: int = 10000,
        n_eval_episodes: int = 5,
        log_path: str = None,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.benchmark = benchmark
        self.train_task_ids = train_task_ids
        self.test_task_ids = test_task_ids
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.log_path = Path(log_path) if log_path else None

        self.eval_results = []
        self.best_mean_reward = -np.inf

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            results = self._evaluate()
            self.eval_results.append(results)

            if self.log_path:
                self._save_results()

            # Log to wandb if available
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log({
                        "eval/train_mean_reward": results["train_mean_reward"],
                        "eval/train_success_rate": results["train_success_rate"],
                        "eval/test_mean_reward": results.get("test_mean_reward", 0),
                        "eval/test_success_rate": results.get("test_success_rate", 0),
                        "step": self.n_calls,
                    })
            except ImportError:
                pass

            # Log summary
            if self.verbose:
                print(f"\n=== Evaluation at step {self.n_calls} ===")
                print(f"Train tasks ({len(self.train_task_ids)}): "
                      f"reward={results['train_mean_reward']:.2f}, "
                      f"success={results['train_success_rate']*100:.1f}%")
                if self.test_task_ids:
                    print(f"Test tasks ({len(self.test_task_ids)}): "
                          f"reward={results['test_mean_reward']:.2f}, "
                          f"success={results['test_success_rate']*100:.1f}%")

        return True

    def _evaluate(self) -> Dict:
        """Evaluate on train and test tasks."""
        results = {"step": self.n_calls}

        # Evaluate train tasks
        train_rewards, train_successes = self._eval_tasks(self.train_task_ids)
        results["train_mean_reward"] = np.mean(train_rewards)
        results["train_success_rate"] = np.mean(train_successes)
        results["train_rewards_per_task"] = {
            self.benchmark.get_task(tid).name: train_rewards[i]
            for i, tid in enumerate(self.train_task_ids)
        }

        # Evaluate test tasks (zero-shot generalization)
        if self.test_task_ids:
            test_rewards, test_successes = self._eval_tasks(self.test_task_ids)
            results["test_mean_reward"] = np.mean(test_rewards)
            results["test_success_rate"] = np.mean(test_successes)
            results["test_rewards_per_task"] = {
                self.benchmark.get_task(tid).name: test_rewards[i]
                for i, tid in enumerate(self.test_task_ids)
            }
        else:
            results["test_mean_reward"] = 0
            results["test_success_rate"] = 0

        return results

    def _eval_tasks(self, task_ids: List[int]):
        """Evaluate policy on a set of tasks."""
        task_rewards = []
        task_successes = []

        obs_keys = [
            "robot0_joint_pos", "robot0_joint_vel", "robot0_eef_pos",
            "robot0_eef_quat", "robot0_gripper_qpos", "object_pos",
            "object_quat", "object_to_eef_pos", "goal_pos",
            "object_to_goal_pos", "task_descriptor",
        ]

        for task_id in task_ids:
            env = self.benchmark.get_task_env(
                task_id,
                use_shaped_reward=True,
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
            )

            episode_rewards = []
            episode_successes = []

            for _ in range(self.n_eval_episodes):
                obs = env.reset()
                flat_obs = np.concatenate([obs[k].flatten() for k in obs_keys if k in obs]).astype(np.float32)

                episode_reward = 0
                done = False

                while not done:
                    action, _ = self.model.predict(flat_obs, deterministic=True)
                    obs, reward, done, info = env.step(action)
                    flat_obs = np.concatenate([obs[k].flatten() for k in obs_keys if k in obs]).astype(np.float32)
                    episode_reward += reward

                episode_rewards.append(episode_reward)
                episode_successes.append(info.get("success", False))

            env.close()
            task_rewards.append(np.mean(episode_rewards))
            task_successes.append(np.mean(episode_successes))

        return task_rewards, task_successes

    def _save_results(self):
        """Save evaluation results to file."""
        self.log_path.mkdir(parents=True, exist_ok=True)

        # Save as JSON
        with open(self.log_path / "eval_results.json", "w") as f:
            json.dump(self.eval_results, f, indent=2)

        # Save summary as CSV
        df = pd.DataFrame([{
            "step": r["step"],
            "train_reward": r["train_mean_reward"],
            "train_success": r["train_success_rate"],
            "test_reward": r.get("test_mean_reward", 0),
            "test_success": r.get("test_success_rate", 0),
        } for r in self.eval_results])
        df.to_csv(self.log_path / "eval_summary.csv", index=False)


def train_single_task_baseline(
    benchmark: CompoSuiteBenchmark,
    task_ids: List[int],
    total_timesteps: int,
    save_path: str,
    seed: int = 42,
):
    """Train separate policies for each task (single-task baseline)."""
    print("\n=== Training Single-Task Baseline ===")

    results = {}

    for task_id in task_ids:
        task_name = benchmark.get_task(task_id).name
        print(f"\nTraining on task: {task_name}")

        # Import the wrapper from train script
        from train_composuite_sb3 import CompoSuiteGymWrapper

        env = DummyVecEnv([lambda tid=task_id: Monitor(CompoSuiteGymWrapper(
            benchmark_name=benchmark.name,
            task_id=tid,
            use_shaped_reward=True,
        ))])

        model = PPO("MlpPolicy", env, verbose=0, seed=seed)
        model.learn(total_timesteps=total_timesteps // len(task_ids))

        # Evaluate
        obs_keys = [
            "robot0_joint_pos", "robot0_joint_vel", "robot0_eef_pos",
            "robot0_eef_quat", "robot0_gripper_qpos", "object_pos",
            "object_quat", "object_to_eef_pos", "goal_pos",
            "object_to_goal_pos", "task_descriptor",
        ]

        eval_env = benchmark.get_task_env(task_id, use_shaped_reward=True,
                                           has_renderer=False, has_offscreen_renderer=False,
                                           use_camera_obs=False)

        rewards = []
        successes = []
        for _ in range(10):
            obs = eval_env.reset()
            flat_obs = np.concatenate([obs[k].flatten() for k in obs_keys if k in obs]).astype(np.float32)
            episode_reward = 0
            done = False
            while not done:
                action, _ = model.predict(flat_obs, deterministic=True)
                obs, reward, done, info = eval_env.step(action)
                flat_obs = np.concatenate([obs[k].flatten() for k in obs_keys if k in obs]).astype(np.float32)
                episode_reward += reward
            rewards.append(episode_reward)
            successes.append(info.get("success", False))

        eval_env.close()
        env.close()

        results[task_name] = {
            "mean_reward": np.mean(rewards),
            "success_rate": np.mean(successes),
        }
        print(f"  Reward: {np.mean(rewards):.2f}, Success: {np.mean(successes)*100:.1f}%")

        # Save model
        model.save(f"{save_path}/single_task_{task_name}")

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=str, default="composuite_full")
    parser.add_argument("--total-timesteps", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=str, default="./composuite_multitask")
    parser.add_argument("--eval-freq", type=int, default=10_000)

    # Split configuration
    parser.add_argument("--split", type=str, default="none",
                        choices=["none", "uniform", "restricted"],
                        help="Train/test split type")
    parser.add_argument("--train-ratio", type=float, default=0.8,
                        help="Train ratio for uniform split")
    parser.add_argument("--restrict-axis", type=str, default="objective",
                        choices=["robot", "object", "obstacle", "objective"])
    parser.add_argument("--restrict-element", type=str, default="push")

    # Baseline comparison
    parser.add_argument("--baseline", type=str, default=None,
                        choices=["single-task"],
                        help="Run baseline comparison")

    # Wandb logging
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--wandb-project", type=str, default="composuite",
                        help="Wandb project name")
    parser.add_argument("--wandb-entity", type=str, default=None,
                        help="Wandb entity (username or team)")
    parser.add_argument("--wandb-name", type=str, default=None,
                        help="Wandb run name")

    args = parser.parse_args()

    # Initialize wandb if enabled
    if args.wandb:
        import wandb
        from stable_baselines3.common.callbacks import BaseCallback

        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name or f"{args.benchmark}_{args.split}",
            config={
                "benchmark": args.benchmark,
                "total_timesteps": args.total_timesteps,
                "n_envs": args.n_envs,
                "seed": args.seed,
                "split": args.split,
                "restrict_axis": args.restrict_axis if args.split == "restricted" else None,
                "restrict_element": args.restrict_element if args.split == "restricted" else None,
            },
            sync_tensorboard=True,
        )

    # Create output directory
    save_path = Path(args.save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    # Get benchmark
    benchmark = get_benchmark(args.benchmark)()
    print(f"Benchmark: {args.benchmark}")
    print(f"Total tasks: {benchmark.n_tasks}")
    print(f"Tasks: {benchmark.get_task_names()}")

    # Determine train/test split
    if args.split == "uniform":
        train_ids, test_ids = get_uniform_train_test_split(
            benchmark, train_ratio=args.train_ratio, seed=args.seed
        )
    elif args.split == "restricted":
        train_ids, test_ids = get_restricted_split(
            benchmark, args.restrict_axis, args.restrict_element, seed=args.seed
        )
    else:
        train_ids = list(range(benchmark.n_tasks))
        test_ids = []

    print(f"\nTrain tasks ({len(train_ids)}): {[benchmark.get_task(i).name for i in train_ids]}")
    print(f"Test tasks ({len(test_ids)}): {[benchmark.get_task(i).name for i in test_ids]}")

    # Run single-task baseline if requested
    if args.baseline == "single-task":
        baseline_results = train_single_task_baseline(
            benchmark, train_ids, args.total_timesteps,
            str(save_path / "baseline"), args.seed
        )
        with open(save_path / "baseline_results.json", "w") as f:
            json.dump(baseline_results, f, indent=2)

    # Create multi-task environment
    print("\n=== Training Multi-Task Policy ===")

    def make_env(rank):
        def _init():
            env = MultiTaskCompoSuiteEnv(
                benchmark_name=args.benchmark,
                task_ids=train_ids,
                use_shaped_reward=True,
            )
            return Monitor(env)
        return _init

    env_fns = [make_env(i) for i in range(args.n_envs)]

    if args.n_envs > 1:
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv(env_fns)

    # Create evaluation callback
    eval_callback = MultiTaskEvalCallback(
        benchmark=benchmark,
        train_task_ids=train_ids,
        test_task_ids=test_ids,
        eval_freq=args.eval_freq,
        n_eval_episodes=5,
        log_path=str(save_path / "logs"),
        verbose=1,
    )

    # Create model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=args.seed,
        tensorboard_log=str(save_path / "tb_logs"),
    )

    # Train
    print(f"\nTraining for {args.total_timesteps} timesteps...")
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=eval_callback,
        progress_bar=True,
    )

    # Save final model
    model.save(str(save_path / "final_model"))
    print(f"\nTraining complete! Model saved to: {save_path / 'final_model'}")

    # Final evaluation summary
    if eval_callback.eval_results:
        final = eval_callback.eval_results[-1]
        print("\n=== Final Results ===")
        print(f"Train tasks: reward={final['train_mean_reward']:.2f}, "
              f"success={final['train_success_rate']*100:.1f}%")
        if test_ids:
            print(f"Test tasks (zero-shot): reward={final['test_mean_reward']:.2f}, "
                  f"success={final['test_success_rate']*100:.1f}%")

        # Log final results to wandb
        if args.wandb:
            import wandb
            wandb.log({
                "final/train_reward": final["train_mean_reward"],
                "final/train_success": final["train_success_rate"],
                "final/test_reward": final.get("test_mean_reward", 0),
                "final/test_success": final.get("test_success_rate", 0),
            })
            wandb.finish()

    env.close()


if __name__ == "__main__":
    main()
