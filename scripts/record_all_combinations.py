#!/usr/bin/env python
"""
Record videos of ALL CompoSuite task combinations.

Complete: 4 robots × 4 objects × 4 obstacles × 4 objectives = 256 tasks ✅

Usage:
    # Record all 256 combinations with random actions (no model needed)
    python scripts/record_all_combinations.py

    # Record with specific filters
    python scripts/record_all_combinations.py --objectives trash_can shelf

    # Create grid video
    python scripts/record_all_combinations.py --grid

    # Record with a trained model
    python scripts/record_all_combinations.py --model-path ./composuite_ppo/final_model

    # Change camera view (frontview, birdview, sideview, agentview)
    python scripts/record_all_combinations.py --camera frontview

    # Quick test with fewer steps
    python scripts/record_all_combinations.py --max-steps 100

Requirements:
    pip install imageio imageio-ffmpeg
"""

import os
import sys
import numpy as np
import imageio
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from libero.libero.envs.composuite import (
    CompoSuiteEnv,
    ROBOTS,
    OBJECTS,
    OBSTACLES,
    OBJECTIVES,
)


def create_video_env(robot, obj, obstacle, objective, camera="agentview"):
    """Create environment with video recording capability."""
    env = CompoSuiteEnv(
        robot=robot,
        object_type=obj,
        obstacle=obstacle,
        objective=objective,
        use_shaped_reward=True,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=[camera],
        camera_heights=256,
        camera_widths=256,
    )
    return env, camera


def flatten_obs(obs, obs_keys):
    """Flatten observation dict to array for policy."""
    return np.concatenate(
        [obs[k].flatten() for k in obs_keys if k in obs]
    ).astype(np.float32)


def record_episode(env, camera_name, model=None, obs_keys=None, max_steps=200):
    """Record a single episode and return frames."""
    frames = []
    obs = env.reset()

    # Get action dimension from robosuite env
    action_dim = env.action_dim

    # Camera image key
    image_key = f"{camera_name}_image"

    for _ in range(max_steps):
        # Get frame
        frame = obs.get(image_key, None)
        if frame is not None:
            # Flip frame vertically (MuJoCo renders upside down)
            frame = np.flipud(frame).copy()
            frames.append(frame)

        # Get action
        if model is not None and obs_keys is not None:
            flat_obs = flatten_obs(obs, obs_keys)
            action, _ = model.predict(flat_obs, deterministic=True)
        else:
            # Random action for robosuite: uniform in [-1, 1]
            action = np.random.uniform(-1, 1, action_dim)

        obs, reward, done, info = env.step(action)

        if done:
            frame = obs.get(image_key, None)
            if frame is not None:
                frame = np.flipud(frame).copy()
                frames.append(frame)
            break

    success = info.get("success", False)
    return frames, success


def add_label_to_frame(frame, label, font_scale=0.4):
    """Add text label to frame using simple drawing (no cv2 dependency)."""
    # Simple approach: just return the frame as-is
    # Labels will be shown in console output
    return frame


def create_grid_video(all_frames_dict, output_path, fps=30):
    """Create a grid video from all robot/object combinations.

    Grid layout: 8 columns x 4 rows
    - Columns: 4 objects x 2 objectives = 8
    - Rows: 4 robots
    """
    # Order: robots as rows, (object, objective) pairs as columns
    robots = ROBOTS  # 4 robots
    objects = OBJECTS  # 4 objects
    objectives = OBJECTIVES  # 2 objectives

    # Create column order: object_objective pairs
    col_order = []
    for obj in objects:
        for objective in objectives:
            col_order.append((obj, objective))

    rows = len(robots)  # 4
    cols = len(col_order)  # 8

    # Get frame dimensions
    sample_key = list(all_frames_dict.keys())[0]
    frame_h, frame_w = all_frames_dict[sample_key][0].shape[:2]

    # Find max length and pad all to same length
    max_len = max(len(frames) for frames in all_frames_dict.values())
    for key, frames in all_frames_dict.items():
        while len(frames) < max_len:
            frames.append(frames[-1] if frames else np.zeros((frame_h, frame_w, 3), dtype=np.uint8))

    # Create grid frames
    grid_frames = []

    for t in range(max_len):
        grid = np.zeros((rows * frame_h, cols * frame_w, 3), dtype=np.uint8)

        for r_idx, robot in enumerate(robots):
            for c_idx, (obj, objective) in enumerate(col_order):
                key = f"{robot}_{obj}_none_{objective}"
                if key in all_frames_dict:
                    frame = all_frames_dict[key][t]
                    grid[r_idx*frame_h:(r_idx+1)*frame_h,
                         c_idx*frame_w:(c_idx+1)*frame_w] = frame

        grid_frames.append(grid)

    # Save video
    imageio.mimsave(output_path, grid_frames, fps=fps)
    print(f"\nGrid video saved to: {output_path}")
    print(f"  Layout: {rows} rows (robots) x {cols} cols (object_objective pairs)")
    print(f"  Resolution: {cols * frame_w} x {rows * frame_h}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Record all CompoSuite combinations")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to trained model (uses random actions if not provided)")
    parser.add_argument("--output-dir", type=str, default="./composuite_all_videos",
                        help="Output directory for videos")
    parser.add_argument("--grid", action="store_true",
                        help="Create grid video of all combinations")
    parser.add_argument("--max-steps", type=int, default=200,
                        help="Max steps per episode")
    parser.add_argument("--fps", type=int, default=30,
                        help="Video FPS")
    parser.add_argument("--robots", nargs="+", default=None,
                        help="Specific robots to record (default: all)")
    parser.add_argument("--objects", nargs="+", default=None,
                        help="Specific objects to record (default: all)")
    parser.add_argument("--objectives", nargs="+", default=None,
                        help="Specific objectives to record (default: all)")
    parser.add_argument("--obstacles", nargs="+", default=None,
                        help="Specific obstacles to record (default: all)")
    parser.add_argument("--camera", type=str, default="frontview",
                        choices=["frontview", "birdview", "agentview", "sideview"],
                        help="Camera view for recording (default: frontview)")
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model if provided
    model = None
    obs_keys = None
    if args.model_path:
        from stable_baselines3 import PPO
        print(f"Loading model from: {args.model_path}")
        model = PPO.load(args.model_path)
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

    # Determine which combinations to record
    robots = args.robots if args.robots else ROBOTS
    objects = args.objects if args.objects else OBJECTS
    objectives = args.objectives if args.objectives else OBJECTIVES
    obstacles = args.obstacles if args.obstacles else OBSTACLES

    total = len(robots) * len(objects) * len(obstacles) * len(objectives)
    print(f"\nRecording {total} combinations:")
    print(f"  Robots: {robots}")
    print(f"  Objects: {objects}")
    print(f"  Obstacles: {obstacles}")
    print(f"  Objectives: {objectives}")
    print(f"  Max steps: {args.max_steps}")
    print(f"  Using: {'trained model' if model else 'random actions'}")
    print()

    # Record all combinations
    all_frames_dict = {}
    results = []
    count = 0

    for robot in robots:
        for obj in objects:
            for obstacle in obstacles:
                for objective in objectives:
                    count += 1
                    task_name = f"{robot}_{obj}_{obstacle}_{objective}"
                    print(f"[{count}/{total}] Recording {task_name}...", end=" ", flush=True)

                    try:
                        env, camera_name = create_video_env(robot, obj, obstacle, objective, args.camera)
                        frames, success = record_episode(env, camera_name, model, obs_keys, args.max_steps)
                        env.close()

                        all_frames_dict[task_name] = frames
                        results.append({
                            "task": task_name,
                            "frames": len(frames),
                            "success": success,
                        })

                        # Save individual video
                        video_path = output_dir / f"{task_name}.mp4"
                        imageio.mimsave(str(video_path), frames, fps=args.fps)
                        print(f"{len(frames)} frames, success={success}")

                    except Exception as e:
                        print(f"ERROR: {e}")
                        results.append({
                            "task": task_name,
                            "frames": 0,
                            "success": False,
                            "error": str(e),
                        })

    # Create grid video
    if args.grid and len(all_frames_dict) > 1:
        print("\nCreating grid video...")
        grid_path = output_dir / "all_combinations_grid.mp4"
        create_grid_video(all_frames_dict, str(grid_path), fps=args.fps)

    # Summary
    print(f"\n{'='*60}")
    print("RECORDING SUMMARY")
    print(f"{'='*60}")
    print(f"Total combinations: {total}")
    print(f"Successfully recorded: {len([r for r in results if r['frames'] > 0])}")
    print(f"Videos saved to: {output_dir}")

    if args.grid:
        print(f"\nGrid video: {output_dir}/all_combinations_grid.mp4")
        print("  Rows: Panda, IIWA, Jaco, Gen3")
        print("  Cols: box_pick, box_push, hollow_pick, hollow_push, plate_pick, plate_push, dumbbell_pick, dumbbell_push")

    # Print table of results
    print(f"\n{'Task':<45} {'Frames':>8} {'Success':>8}")
    print("-" * 65)
    for r in results:
        status = "Yes" if r["success"] else "No"
        if "error" in r:
            status = "ERROR"
        print(f"{r['task']:<45} {r['frames']:>8} {status:>8}")


if __name__ == "__main__":
    main()
