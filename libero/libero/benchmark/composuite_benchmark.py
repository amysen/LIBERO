"""
CompoSuite Benchmark for LIBERO.

Provides benchmark classes for compositional multi-task RL evaluation,
following the LIBERO benchmark interface.

The benchmark generates tasks by combining elements from 4 compositional axes:
- Robot: Panda, IIWA, Jaco, Gen3
- Object: box, hollow_box, plate, dumbbell
- Obstacle: none, object_wall, object_door, goal_wall
- Objective: pick_and_place, push (extensible to trash_can, shelf)

Current: 4 × 4 × 4 × 2 = 128 tasks
"""

import os
import itertools
from typing import List, NamedTuple, Optional
import numpy as np

from libero.libero.benchmark import Benchmark, register_benchmark, Task
from libero.libero.envs.composuite import (
    CompoSuiteEnv,
    ROBOTS,
    OBJECTS,
    OBSTACLES,
    OBJECTIVES,
    CLUTTER,
)


class CompoSuiteTask(NamedTuple):
    """A compositional task defined by its 5 axes."""

    name: str
    language: str
    robot: str
    object_type: str
    obstacle: str
    objective: str
    clutter: str = "none"

    def to_env_kwargs(self) -> dict:
        """Convert task to environment kwargs."""
        return {
            "robot": self.robot,
            "object_type": self.object_type,
            "obstacle": self.obstacle,
            "objective": self.objective,
            "clutter": self.clutter,
        }


def generate_composuite_tasks(
    robots: List[str] = None,
    objects: List[str] = None,
    obstacles: List[str] = None,
    objectives: List[str] = None,
    clutters: List[str] = None,
) -> List[CompoSuiteTask]:
    """
    Generate all compositional task combinations.

    Args:
        robots: List of robot types (default: all available)
        objects: List of object types (default: all available)
        obstacles: List of obstacle types (default: all available)
        objectives: List of objective types (default: all available)
        clutters: List of clutter types (default: ["none"] for backwards-
            compatible behaviour; pass CLUTTER for the full sweep).

    Returns:
        List of CompoSuiteTask instances
    """
    robots = robots or ROBOTS
    objects = objects or OBJECTS
    obstacles = obstacles or OBSTACLES
    objectives = objectives or OBJECTIVES
    clutters = clutters or ["none"]

    tasks = []
    for robot, obj, obs, goal, clutter in itertools.product(
        robots, objects, obstacles, objectives, clutters
    ):
        # Keep the legacy 4-axis name when clutter is "none" so existing
        # task identifiers, presets and result files continue to match.
        if clutter == "none":
            name = f"{robot}_{obj}_{obs}_{goal}"
        else:
            name = f"{robot}_{obj}_{obs}_{goal}_{clutter}"
        language = _generate_language_description(robot, obj, obs, goal, clutter)
        tasks.append(
            CompoSuiteTask(
                name=name,
                language=language,
                robot=robot,
                object_type=obj,
                obstacle=obs,
                objective=goal,
                clutter=clutter,
            )
        )

    return tasks


def _generate_language_description(
    robot: str, obj: str, obstacle: str, objective: str, clutter: str = "none"
) -> str:
    """Generate natural language description of the task."""
    obj_name = obj.replace("_", " ")

    if objective == "pick_and_place":
        action = f"pick up the {obj_name} and place it in the wooden tray"
    elif objective == "push":
        action = f"push the {obj_name} to the target bin"
    elif objective == "trash_can":
        action = f"pick up the {obj_name} and drop it in the trash can"
    elif objective == "shelf":
        action = f"pick up the {obj_name} and place it on the shelf"
    else:
        action = f"manipulate the {obj_name}"

    if obstacle != "none":
        obstacle_desc = obstacle.replace("_", " ")
        action = f"{action} while avoiding the {obstacle_desc}"

    if clutter == "all_objects":
        action = f"{action} (other objects are present as distractors)"
    elif clutter == "decoys":
        action = f"{action} (colored decoys of the same shape are present as distractors)"
    elif clutter == "random":
        action = f"{action} (random clutter objects are present as distractors)"

    return action


class CompoSuiteBenchmark(Benchmark):
    """
    Base class for CompoSuite benchmarks.

    Unlike LIBERO benchmarks which use BDDL files, CompoSuite benchmarks
    programmatically generate tasks from compositional axes.
    """

    def __init__(
        self,
        robots: List[str] = None,
        objects: List[str] = None,
        obstacles: List[str] = None,
        objectives: List[str] = None,
        clutters: List[str] = None,
        task_order_index: int = 0,
    ):
        super().__init__(task_order_index=task_order_index)

        self.robots = robots or ROBOTS
        self.objects = objects or OBJECTS
        self.obstacles = obstacles or OBSTACLES
        self.objectives = objectives or OBJECTIVES
        self.clutters = clutters or ["none"]

        self._make_benchmark()

    def _make_benchmark(self):
        """Generate all tasks for this benchmark."""
        self.tasks = generate_composuite_tasks(
            robots=self.robots,
            objects=self.objects,
            obstacles=self.obstacles,
            objectives=self.objectives,
            clutters=self.clutters,
        )
        self.n_tasks = len(self.tasks)

    def get_task(self, i: int) -> CompoSuiteTask:
        """Get task by index."""
        return self.tasks[i]

    def get_task_env(self, i: int, **kwargs) -> CompoSuiteEnv:
        """
        Create environment for task i.

        Args:
            i: Task index
            **kwargs: Additional kwargs passed to CompoSuiteEnv

        Returns:
            CompoSuiteEnv instance configured for the task
        """
        task = self.get_task(i)
        env_kwargs = task.to_env_kwargs()
        env_kwargs.update(kwargs)
        return CompoSuiteEnv(**env_kwargs)

    def get_task_names(self) -> List[str]:
        """Get list of all task names."""
        return [task.name for task in self.tasks]

    def get_task_by_name(self, name: str) -> Optional[CompoSuiteTask]:
        """Get task by name."""
        for task in self.tasks:
            if task.name == name:
                return task
        return None

    # Override BDDL-specific methods to raise informative errors
    def get_task_bddl_file_path(self, i):
        raise NotImplementedError(
            "CompoSuite tasks are generated programmatically, not from BDDL files. "
            "Use get_task_env() to create an environment."
        )

    def get_task_demonstration(self, i):
        raise NotImplementedError(
            "CompoSuite benchmarks are designed for RL, not imitation learning. "
            "Demonstrations are not provided by default."
        )

    def get_task_init_states(self, i):
        raise NotImplementedError(
            "CompoSuite uses randomized initialization. "
            "Set deterministic_reset=True and seed the environment for reproducibility."
        )


@register_benchmark
class COMPOSUITE_PICKPLACE(CompoSuiteBenchmark):
    """
    CompoSuite benchmark with pick-and-place objective only.

    This is a minimal benchmark for testing the integration.
    Uses: 1 robot x 1 object x 1 obstacle x 1 objective = 1 task
    """

    def __init__(self, task_order_index=0):
        super().__init__(
            robots=["Panda"],
            objects=["box"],
            obstacles=["none"],
            objectives=["pick_and_place"],
            task_order_index=task_order_index,
        )
        self.name = "composuite_pickplace"


@register_benchmark
class COMPOSUITE_PUSH(CompoSuiteBenchmark):
    """
    CompoSuite benchmark with push objective only.
    """

    def __init__(self, task_order_index=0):
        super().__init__(
            robots=["Panda"],
            objects=["box"],
            obstacles=["none"],
            objectives=["push"],
            task_order_index=task_order_index,
        )
        self.name = "composuite_push"


@register_benchmark
class COMPOSUITE_FULL(CompoSuiteBenchmark):
    """
    Full CompoSuite benchmark with all available tasks.

    Currently: 1 robot x 1 object x 1 obstacle x 2 objectives = 2 tasks
    Full version: 4 robots x 4 objects x 4 obstacles x 4 objectives = 256 tasks
    """

    def __init__(self, task_order_index=0):
        super().__init__(
            robots=ROBOTS,
            objects=OBJECTS,
            obstacles=OBSTACLES,
            objectives=OBJECTIVES,
            task_order_index=task_order_index,
        )
        self.name = "composuite_full"


# Utility functions for evaluation settings from CompoSuite paper

def get_uniform_train_test_split(
    benchmark: CompoSuiteBenchmark,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple:
    """
    Split tasks into train/test sets using uniform random sampling.

    This is the "Uniform sampling" setting from the CompoSuite paper.
    """
    np.random.seed(seed)
    n_tasks = benchmark.n_tasks
    n_train = int(n_tasks * train_ratio)

    indices = np.random.permutation(n_tasks)
    train_indices = indices[:n_train].tolist()
    test_indices = indices[n_train:].tolist()

    return train_indices, test_indices


def get_restricted_split(
    benchmark: CompoSuiteBenchmark,
    restricted_axis: str,
    restricted_element: str,
    seed: int = 42,
) -> tuple:
    """
    Split tasks using restricted sampling (one element from one axis restricted).

    This is the "Restricted sampling" setting from the CompoSuite paper.
    The agent sees only one task with the restricted element for training,
    and must generalize to all other tasks with that element.

    Args:
        benchmark: CompoSuiteBenchmark instance
        restricted_axis: Which axis to restrict ("robot", "object", "obstacle", "objective")
        restricted_element: Which element to restrict (e.g., "Panda", "box")

    Returns:
        (train_indices, test_indices)
    """
    np.random.seed(seed)

    train_indices = []
    test_indices = []

    for i, task in enumerate(benchmark.tasks):
        task_element = getattr(task, restricted_axis if restricted_axis != "object" else "object_type")

        if task_element == restricted_element:
            test_indices.append(i)
        else:
            train_indices.append(i)

    # Add one restricted task to training
    if test_indices:
        train_indices.append(test_indices.pop(0))

    return train_indices, test_indices
