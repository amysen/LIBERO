#!/usr/bin/env python
"""
Train a policy on CompoSuite tasks using Stable-Baselines3.

Usage:
    python scripts/train_composuite_sb3.py

Requirements:
    pip install stable-baselines3 gymnasium
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

from libero.libero.benchmark import get_benchmark


class CompoSuiteGymWrapper(gym.Env):
    """Gymnasium wrapper for CompoSuite environment."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        benchmark_name: str = "composuite_pickplace",
        task_id: int = 0,
        use_shaped_reward: bool = True,
        render_mode: str = None,
    ):
        super().__init__()

        self.render_mode = render_mode
        has_renderer = render_mode == "human"

        # Create the CompoSuite environment
        benchmark = get_benchmark(benchmark_name)()
        self._env = benchmark.get_task_env(
            task_id,
            use_shaped_reward=use_shaped_reward,
            has_renderer=has_renderer,
            has_offscreen_renderer=False,
            use_camera_obs=False,
        )

        # Define observation space (flatten all observations)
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

        # Define action space
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self._env.action_dim,), dtype=np.float32
        )

    def _flatten_obs(self, obs):
        """Flatten observation dict to array."""
        return np.concatenate(
            [obs[k].flatten() for k in self._obs_keys if k in obs]
        ).astype(np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._env.seed(seed)
        obs = self._env.reset()
        return self._flatten_obs(obs), {}

    def step(self, action):
        obs, reward, done, info = self._env.step(action)
        truncated = False  # CompoSuite handles truncation internally
        return self._flatten_obs(obs), reward, done, truncated, info

    def render(self):
        if self.render_mode == "human":
            self._env.render()

    def close(self):
        self._env.close()


def make_env(benchmark_name, task_id, use_shaped_reward, rank, seed=0, render_mode=None):
    """Create a wrapped environment."""
    def _init():
        env = CompoSuiteGymWrapper(
            benchmark_name=benchmark_name,
            task_id=task_id,
            use_shaped_reward=use_shaped_reward,
            render_mode=render_mode if rank == 0 else None,  # Only render first env
        )
        env = Monitor(env)
        return env
    return _init


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=str, default="composuite_pickplace")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--total-timesteps", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=str, default="./composuite_ppo")
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--sparse-reward", action="store_true")
    parser.add_argument("--render", action="store_true", help="Watch training live (slower)")
    args = parser.parse_args()

    print(f"Training on benchmark: {args.benchmark}, task: {args.task_id}")
    print(f"Using {'sparse' if args.sparse_reward else 'shaped'} rewards")
    if args.render:
        print("Live rendering enabled (training will be slower)")
        args.n_envs = 1  # Force single env for rendering

    # Determine render mode
    render_mode = "human" if args.render else None

    # Create vectorized environment
    env_fns = [
        make_env(args.benchmark, args.task_id, not args.sparse_reward, i, args.seed, render_mode)
        for i in range(args.n_envs)
    ]

    if args.n_envs > 1:
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv(env_fns)

    # Create evaluation environment
    eval_env = DummyVecEnv([
        make_env(args.benchmark, args.task_id, not args.sparse_reward, 0, args.seed + 100)
    ])

    # Create callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{args.save_path}/best",
        log_path=f"{args.save_path}/logs",
        eval_freq=args.eval_freq // args.n_envs,
        n_eval_episodes=10,
        deterministic=True,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000 // args.n_envs,
        save_path=f"{args.save_path}/checkpoints",
        name_prefix="composuite_ppo",
    )

    # Create PPO agent (similar hyperparams to CompoSuite paper)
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
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        seed=args.seed,
        tensorboard_log=f"{args.save_path}/tb_logs",
    )

    print(f"\nStarting training for {args.total_timesteps} timesteps...")
    print(f"Checkpoints will be saved to: {args.save_path}")

    # Train
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True,
    )

    # Save final model
    model.save(f"{args.save_path}/final_model")
    print(f"\nTraining complete! Final model saved to: {args.save_path}/final_model")

    # Cleanup
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
