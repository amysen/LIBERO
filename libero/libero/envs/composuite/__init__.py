"""
CompoSuite integration for LIBERO.

This module provides compositional multi-task RL environments based on:
"CompoSuite: A Compositional Reinforcement Learning Benchmark"
(Mendez et al., 2022)

Implements 256 tasks from 4 compositional axes (COMPLETE!):
- Robots: Panda, IIWA, Jaco, Gen3
- Objects: box, hollow_box, plate, dumbbell
- Obstacles: none, object_wall, object_door, goal_wall
- Objectives: pick_and_place, push, trash_can, shelf

Usage:
    from libero.libero.envs.composuite import CompoSuiteEnv

    # Create a task with different objectives
    env = CompoSuiteEnv(
        robot="Panda",
        object_type="box",
        obstacle="object_wall",  # or "goal_wall", "object_door", "none"
        objective="trash_can",   # or "pick_and_place", "push", "shelf"
        use_shaped_reward=True,
    )

    obs = env.reset()
    for _ in range(500):
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        if done:
            break
"""

from libero.libero.envs.composuite.composuite_env import (
    CompoSuiteEnv,
    ROBOTS,
    OBJECTS,
    OBSTACLES,
    OBJECTIVES,
    ROBOT_MAPPING,
)
from libero.libero.envs.composuite.rewards import (
    StagedReward,
    PickAndPlaceReward,
    PushReward,
    get_reward_function,
)
from libero.libero.envs.composuite.objects import (
    CompoSuiteBox,
    CompoSuiteHollowBox,
    CompoSuitePlate,
    CompoSuiteDumbbell,
    TargetBin,
    TargetBinObject,
    CLUTTER,
    get_clutter_objects,
)
from libero.libero.envs.composuite.robots import (
    MountedIIWA,
    MountedJaco,
    MountedGen3,
)

__all__ = [
    "CompoSuiteEnv",
    "ROBOTS",
    "OBJECTS",
    "OBSTACLES",
    "OBJECTIVES",
    "ROBOT_MAPPING",
    "StagedReward",
    "PickAndPlaceReward",
    "PushReward",
    "get_reward_function",
    "CompoSuiteBox",
    "CompoSuiteHollowBox",
    "CompoSuitePlate",
    "CompoSuiteDumbbell",
    "TargetBin",
    "TargetBinObject",
    "CLUTTER",
    "get_clutter_objects",
    "MountedIIWA",
    "MountedJaco",
    "MountedGen3",
]
