# CompoSuite Integration for LIBERO

A compositional multi-task reinforcement learning benchmark integrated into LIBERO.

Based on: ["CompoSuite: A Compositional Reinforcement Learning Benchmark"](https://arxiv.org/abs/2207.04136) (Mendez et al., 2022)

---

## Overview

CompoSuite creates tasks by combining **4 compositional axes**:

```
Robot × Object × Obstacle × Objective = Task
```

This allows testing whether RL algorithms can learn **compositional structure** and generalize to unseen combinations.

---

## Installation

```bash
cd /home/amy/Projects/LIBERO
pip install stable-baselines3 gymnasium pandas wandb imageio imageio-ffmpeg
```

---

## Quick Start

### Train a Policy
```bash
# Single task
python scripts/train_composuite_sb3.py --total-timesteps 500000

# Multi-task
python scripts/train_composuite_multitask.py --total-timesteps 500000

# With wandb logging
python scripts/train_composuite_multitask.py --wandb --wandb-project composuite
```

### Evaluate
```bash
python scripts/eval_composuite.py --model-path ./composuite_ppo/final_model --render
```

### Record Videos
```bash
# Record single task
python scripts/record_composuite.py --model-path ./composuite_ppo/final_model --n-episodes 4 --grid

# Record all 128 combinations (4×4×4×2)
python scripts/record_all_combinations.py --grid --camera frontview

# Record specific obstacles
python scripts/record_all_combinations.py --obstacles object_wall goal_wall --camera frontview
```

---

## Implementation Status

### Compositional Axes

| Axis | Implemented | Full CompoSuite |
|------|-------------|-----------------|
| **Robots** | Panda, IIWA, Jaco, Gen3 | Panda, IIWA, Jaco, Gen3 |
| **Objects** | box, hollow_box, plate, dumbbell | box, hollow_box, plate, dumbbell |
| **Obstacles** | none, object_wall, object_door, goal_wall | none, object_wall, object_door, goal_wall |
| **Objectives** | pick_and_place, push, trash_can, shelf | pick_and_place, push, trash_can, shelf |

**Current:** 4 × 4 × 4 × 4 = **256 tasks** ✅ **COMPLETE!**

### Files

#### Core Environment
| File | Description | Status |
|------|-------------|--------|
| `libero/libero/envs/composuite/composuite_env.py` | Main environment | ✅ |
| `libero/libero/envs/composuite/rewards.py` | Staged rewards | ✅ |
| `libero/libero/envs/composuite/objects.py` | Object definitions | ✅ |
| `libero/libero/envs/composuite/robots.py` | Robot configurations | ✅ |
| `libero/libero/envs/composuite/__init__.py` | Module exports | ✅ |

#### Benchmark
| File | Description | Status |
|------|-------------|--------|
| `libero/libero/benchmark/composuite_benchmark.py` | Benchmark classes | ✅ |

#### Scripts
| File | Description | Status |
|------|-------------|--------|
| `scripts/train_composuite_sb3.py` | Single-task PPO | ✅ |
| `scripts/train_composuite_multitask.py` | Multi-task + eval | ✅ |
| `scripts/eval_composuite.py` | Evaluation | ✅ |
| `scripts/record_composuite.py` | Video recording | ✅ |
| `scripts/run_composuite_example.py` | Basic example | ✅ |
| `scripts/test_composuite.py` | Integration tests | ✅ |

#### Assets
| File | Description | Status |
|------|-------------|--------|
| `libero/libero/assets/composuite_objects/composuite_box.xml` | Box object | ✅ |
| `libero/libero/assets/composuite_objects/composuite_hollow_box.xml` | Hollow box object | ✅ |
| `libero/libero/assets/composuite_objects/composuite_plate.xml` | Plate object | ✅ |
| `libero/libero/assets/composuite_objects/composuite_dumbbell.xml` | Dumbbell object | ✅ |
| `libero/libero/assets/composuite_objects/composuite_object_wall.xml` | Object wall obstacle | ✅ |
| `libero/libero/assets/composuite_objects/composuite_object_door.xml` | Object door obstacle | ✅ |
| `libero/libero/assets/composuite_objects/composuite_goal_wall.xml` | Goal wall obstacle | ✅ |
| `libero/libero/assets/composuite_objects/composuite_trash_can.xml` | Trash can (goal object) | ✅ |
| `libero/libero/assets/composuite_objects/composuite_shelf.xml` | Shelf (goal object) | ✅ |

---

## Features

### Staged Rewards

Each objective has reward stages that guide learning:

| Objective | Stages |
|-----------|--------|
| pick_and_place | reach → grasp → lift → approach → lower → success |
| push | reach → grasp → approach → success |
| trash_can | reach → grasp → lift → approach → drop → success |
| shelf | reach → grasp → lift → align → approach → success |

### Task Descriptors

Multi-hot vector encoding the task components:
```python
env.task_descriptor  # e.g., [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
                     #        └─robot─┘ └─object─┘ └obstacle─┘ └objective┘
                     #        4 robots   4 objects  4 obstacles 4 objectives = 16 dims
```

### Train/Test Splits

```python
from libero.libero.benchmark.composuite_benchmark import (
    get_uniform_train_test_split,
    get_restricted_split,
)

# Random 80/20 split
train_ids, test_ids = get_uniform_train_test_split(benchmark, train_ratio=0.8)

# Hold out one element for generalization test
train_ids, test_ids = get_restricted_split(benchmark, "objective", "push")
```

---

## Usage Examples

### Python API

```python
from libero.libero.benchmark import get_benchmark

# Get benchmark
benchmark = get_benchmark("composuite_full")()
print(benchmark.get_task_names())  # ['Panda_box_none_pick_and_place', ...]

# Create environment
env = benchmark.get_task_env(0, use_shaped_reward=True)

# Or create directly with obstacles
from libero.libero.envs.composuite import CompoSuiteEnv

env = CompoSuiteEnv(
    robot="Panda",
    object_type="box",
    obstacle="object_wall",  # or "goal_wall", "object_door", "none"
    objective="pick_and_place"
)

# Run episode
obs = env.reset()
for _ in range(500):
    action = env.action_space.sample()
    obs, reward, done, info = env.step(action)
    print(f"Stage: {info['stage']}, Reward: {reward:.3f}")
    if done:
        break
```

### Command Line

```bash
# Train on all tasks
python scripts/train_composuite_multitask.py

# Test compositional generalization (hold out 'push')
python scripts/train_composuite_multitask.py \
    --split restricted \
    --restrict-axis objective \
    --restrict-element push

# Compare multi-task vs single-task baseline
python scripts/train_composuite_multitask.py --baseline single-task

# Train with live visualization
python scripts/train_composuite_sb3.py --render

# Train with wandb
python scripts/train_composuite_multitask.py \
    --wandb \
    --wandb-project composuite \
    --wandb-name "experiment_1"
```

---

## Evaluation Settings (from paper)

### 1. Training Performance
Evaluate on tasks seen during training.

### 2. Zero-Shot Generalization
Evaluate on held-out task combinations using task descriptor.

### 3. Uniform Sampling
Random train/test split of task combinations.

### 4. Restricted Sampling
Hold out one element from one axis (e.g., all IIWA tasks in test set).

---

## Metrics

| Metric | Description |
|--------|-------------|
| `train_mean_reward` | Average reward on training tasks |
| `train_success_rate` | Success rate on training tasks |
| `test_mean_reward` | Zero-shot reward on held-out tasks |
| `test_success_rate` | Zero-shot success rate |

---

## Implementation Status

| Component | Status |
|-----------|--------|
| 4 robots (Panda, IIWA, Jaco, Gen3) | ✅ Complete |
| 4 objects (box, hollow_box, plate, dumbbell) | ✅ Complete |
| 4 obstacles (none, object_wall, object_door, goal_wall) | ✅ Complete |
| 4 objectives (pick_and_place, push, trash_can, shelf) | ✅ Complete |
| **Total: 256 tasks (4×4×4×4)** | ✅ **COMPLETE!** |

### Future Research Directions

#### Compositional Policy Architecture
Modular networks with separate module per axis (as in the CompoSuite paper):
```
obstacle_module → object_module → objective_module → robot_module → action
```

This would allow testing compositional generalization at the policy level, not just task level.

---

## References

- [CompoSuite Paper](https://arxiv.org/abs/2207.04136)
- [CompoSuite GitHub](https://github.com/Lifelong-ML/CompoSuite)
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- [robosuite](https://robosuite.ai/)
