#!/usr/bin/env python
"""
Record evaluation videos and optionally create a grid view.

Usage:
    python scripts/record_composuite.py --model-path ./composuite_ppo/final_model --n-episodes 4 --grid

Requirements:
    pip install imageio imageio-ffmpeg
"""

import os
import numpy as np
import imageio
from pathlib import Path

from stable_baselines3 import PPO
from libero.libero.benchmark import get_benchmark


def create_video_env(benchmark_name, task_id, use_shaped_reward=True):
    """Create environment with video recording capability."""
    benchmark = get_benchmark(benchmark_name)()
    env = benchmark.get_task_env(
        task_id,
        use_shaped_reward=use_shaped_reward,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview"],
        camera_heights=256,
        camera_widths=256,
    )
    return env


def flatten_obs(obs, obs_keys):
    """Flatten observation dict to array for policy."""
    return np.concatenate(
        [obs[k].flatten() for k in obs_keys if k in obs]
    ).astype(np.float32)


def record_episode(env, model, obs_keys, max_steps=500):
    """Record a single episode and return frames."""
    frames = []
    obs = env.reset()

    for _ in range(max_steps):
        # Get frame
        frame = obs.get("agentview_image", None)
        if frame is not None:
            frames.append(frame)

        # Get action from policy
        flat_obs = flatten_obs(obs, obs_keys)
        action, _ = model.predict(flat_obs, deterministic=True)

        obs, reward, done, info = env.step(action)

        if done:
            # Capture final frame
            frame = obs.get("agentview_image", None)
            if frame is not None:
                frames.append(frame)
            break

    success = info.get("success", False)
    return frames, success


def create_grid_video(all_frames, output_path, fps=30):
    """Create a grid video from multiple episode recordings."""
    n_episodes = len(all_frames)

    # Determine grid size
    if n_episodes <= 2:
        rows, cols = 1, n_episodes
    elif n_episodes <= 4:
        rows, cols = 2, 2
    elif n_episodes <= 6:
        rows, cols = 2, 3
    elif n_episodes <= 9:
        rows, cols = 3, 3
    else:
        rows, cols = 4, 4

    # Pad episodes to same length
    max_len = max(len(frames) for frames in all_frames)
    for frames in all_frames:
        while len(frames) < max_len:
            frames.append(frames[-1] if frames else np.zeros((256, 256, 3), dtype=np.uint8))

    # Create grid frames
    grid_frames = []
    frame_h, frame_w = all_frames[0][0].shape[:2]

    for t in range(max_len):
        grid = np.zeros((rows * frame_h, cols * frame_w, 3), dtype=np.uint8)

        for i, frames in enumerate(all_frames):
            if i >= rows * cols:
                break
            r, c = i // cols, i % cols
            grid[r*frame_h:(r+1)*frame_h, c*frame_w:(c+1)*frame_w] = frames[t]

        grid_frames.append(grid)

    # Save video
    imageio.mimsave(output_path, grid_frames, fps=fps)
    print(f"Grid video saved to: {output_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--benchmark", type=str, default="composuite_pickplace")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--n-episodes", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="./composuite_videos")
    parser.add_argument("--grid", action="store_true", help="Create grid video")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"Loading model from: {args.model_path}")
    model = PPO.load(args.model_path)

    # Observation keys for policy
    obs_keys = [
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

    # Record episodes
    all_frames = []
    successes = []

    for ep in range(args.n_episodes):
        print(f"Recording episode {ep + 1}/{args.n_episodes}...")

        env = create_video_env(args.benchmark, args.task_id)
        frames, success = record_episode(env, model, obs_keys)
        env.close()

        all_frames.append(frames)
        successes.append(success)

        # Save individual video
        video_path = output_dir / f"episode_{ep + 1}.mp4"
        imageio.mimsave(str(video_path), frames, fps=args.fps)
        print(f"  Episode {ep + 1}: {len(frames)} frames, success={success}")

    # Create grid video
    if args.grid and len(all_frames) > 1:
        grid_path = output_dir / "grid_view.mp4"
        create_grid_video(all_frames, str(grid_path), fps=args.fps)

    print(f"\n=== Results ===")
    print(f"Success rate: {np.mean(successes) * 100:.1f}%")
    print(f"Videos saved to: {output_dir}")


if __name__ == "__main__":
    main()
