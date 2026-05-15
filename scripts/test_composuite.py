#!/usr/bin/env python
"""
Test script for CompoSuite integration with LIBERO.

This script verifies that the CompoSuite environment and benchmark
are properly integrated and can be used for RL training.

Usage:
    python scripts/test_composuite.py
"""

import sys
import numpy as np


def test_benchmark_registration():
    """Test that CompoSuite benchmarks are properly registered."""
    print("\n=== Testing Benchmark Registration ===")

    from libero.libero.benchmark import get_benchmark_dict

    benchmarks = get_benchmark_dict()
    print(f"Available benchmarks: {list(benchmarks.keys())}")

    # Check CompoSuite benchmarks are registered
    composuite_benchmarks = [k for k in benchmarks.keys() if "composuite" in k]
    print(f"CompoSuite benchmarks: {composuite_benchmarks}")

    assert "composuite_pickplace" in benchmarks, "COMPOSUITE_PICKPLACE not registered"
    assert "composuite_push" in benchmarks, "COMPOSUITE_PUSH not registered"
    assert "composuite_full" in benchmarks, "COMPOSUITE_FULL not registered"

    print("[PASS] All CompoSuite benchmarks registered successfully")
    return True


def test_benchmark_tasks():
    """Test that CompoSuite benchmarks generate tasks correctly."""
    print("\n=== Testing Benchmark Tasks ===")

    from libero.libero.benchmark import get_benchmark

    # Test pick-place benchmark
    benchmark = get_benchmark("composuite_pickplace")()
    print(f"\nCOMPOSUITE_PICKPLACE:")
    print(f"  Number of tasks: {benchmark.n_tasks}")
    for i in range(benchmark.n_tasks):
        task = benchmark.get_task(i)
        print(f"  Task {i}: {task.name}")
        print(f"    Language: {task.language}")

    # Test full benchmark
    benchmark = get_benchmark("composuite_full")()
    print(f"\nCOMPOSUITE_FULL:")
    print(f"  Number of tasks: {benchmark.n_tasks}")
    print(f"  Task names: {benchmark.get_task_names()}")

    print("[PASS] Benchmark tasks generated successfully")
    return True


def test_reward_functions():
    """Test that reward functions work correctly."""
    print("\n=== Testing Reward Functions ===")

    from libero.libero.envs.composuite.rewards import (
        PickAndPlaceReward,
        PushReward,
        get_reward_function,
    )

    # Test pick-and-place reward
    reward_fn = PickAndPlaceReward()

    # Simulate different stages
    test_states = [
        # Stage 1: Reaching
        {
            "gripper_pos": np.array([0.0, 0.0, 1.0]),
            "object_pos": np.array([0.2, 0.2, 0.9]),
            "goal_pos": np.array([0.15, 0.2, 0.9]),
            "object_grasped": False,
            "table_height": 0.9,
        },
        # Stage 2: Grasped and lifting
        {
            "gripper_pos": np.array([0.2, 0.2, 1.0]),
            "object_pos": np.array([0.2, 0.2, 1.0]),
            "goal_pos": np.array([0.15, 0.2, 0.9]),
            "object_grasped": True,
            "table_height": 0.9,
        },
        # Stage 3: Approaching goal
        {
            "gripper_pos": np.array([0.15, 0.2, 1.0]),
            "object_pos": np.array([0.15, 0.2, 1.0]),
            "goal_pos": np.array([0.15, 0.2, 0.9]),
            "object_grasped": True,
            "table_height": 0.9,
        },
    ]

    print("\nPick-and-Place Reward Stages:")
    for i, state in enumerate(test_states):
        reward, info = reward_fn.compute_reward(state)
        print(f"  State {i + 1}: reward={reward:.4f}, stage={info['stage']}")

    # Test factory function
    reward_fn = get_reward_function("push")
    assert isinstance(reward_fn, PushReward), "Factory function failed"

    print("[PASS] Reward functions working correctly")
    return True


def test_environment_creation():
    """Test that CompoSuite environment can be created."""
    print("\n=== Testing Environment Creation ===")

    try:
        from libero.libero.envs.composuite import CompoSuiteEnv

        # Create environment (this may fail if robosuite/mujoco not available)
        print("Creating CompoSuiteEnv...")
        env = CompoSuiteEnv(
            robot="Panda",
            object_type="box",
            obstacle="none",
            objective="pick_and_place",
            use_shaped_reward=True,
            use_task_descriptor=True,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
        )

        print(f"  Task name: {env.task_name}")
        print(f"  Task descriptor shape: {env.task_descriptor.shape}")
        print(f"  Task descriptor: {env.task_descriptor}")

        # Try to reset
        print("Resetting environment...")
        obs = env.reset()
        print(f"  Observation keys: {list(obs.keys())}")

        # Try a few steps
        print("Taking random actions...")
        for i in range(5):
            action = np.random.uniform(-1, 1, env.action_dim)
            obs, reward, done, info = env.step(action)
            print(f"  Step {i + 1}: reward={reward:.4f}, done={done}, stage={info.get('stage', 'N/A')}")

        env.close()
        print("[PASS] Environment creation and stepping successful")
        return True

    except ImportError as e:
        print(f"[SKIP] Could not import required packages: {e}")
        return None
    except Exception as e:
        print(f"[FAIL] Environment creation failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_benchmark_env_creation():
    """Test creating environments through the benchmark interface."""
    print("\n=== Testing Benchmark Environment Creation ===")

    try:
        from libero.libero.benchmark import get_benchmark

        benchmark = get_benchmark("composuite_pickplace")()

        print(f"Creating environment for task 0...")
        env = benchmark.get_task_env(
            0,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
        )

        task = benchmark.get_task(0)
        print(f"  Task: {task.name}")
        print(f"  Env task name: {env.task_name}")

        obs = env.reset()
        print(f"  Reset successful, obs keys: {list(obs.keys())}")

        env.close()
        print("[PASS] Benchmark environment creation successful")
        return True

    except Exception as e:
        print(f"[FAIL] Benchmark environment creation failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("CompoSuite Integration Tests for LIBERO")
    print("=" * 60)

    results = {}

    # Tests that don't require robosuite
    results["benchmark_registration"] = test_benchmark_registration()
    results["benchmark_tasks"] = test_benchmark_tasks()
    results["reward_functions"] = test_reward_functions()

    # Tests that require robosuite (may be skipped)
    results["environment_creation"] = test_environment_creation()
    if results["environment_creation"] is not None:
        results["benchmark_env_creation"] = test_benchmark_env_creation()

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    passed = sum(1 for v in results.values() if v is True)
    failed = sum(1 for v in results.values() if v is False)
    skipped = sum(1 for v in results.values() if v is None)

    for name, result in results.items():
        status = "PASS" if result is True else "FAIL" if result is False else "SKIP"
        print(f"  {name}: {status}")

    print(f"\nTotal: {passed} passed, {failed} failed, {skipped} skipped")

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
