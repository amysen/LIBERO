"""
CompoSuite Compositional Environment for LIBERO.

This environment implements compositional multi-task RL with 4 axes:
- Robot: Different robot arms (Panda, IIWA, Jaco, Gen3)
- Object: Different graspable objects (box, hollow_box, plate, dumbbell)
- Obstacle: Different obstacles (none, object_wall, object_door, goal_wall)
- Objective: Different task objectives (pick_and_place, push, trash_can, shelf)

Based on: "CompoSuite: A Compositional Reinforcement Learning Benchmark"
(Mendez et al., 2022)
"""

import logging
import os
import numpy as np
from typing import Dict, Optional, Tuple, List

from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import UniformRandomSampler
from robosuite.utils.observables import Observable, sensor
import robosuite.utils.transform_utils as T

from libero.libero.envs.arenas.table_arena import TableArena
from libero.libero.envs.composuite.rewards import get_reward_function, StagedReward
from libero.libero.envs.composuite.objects import (
    CompoSuiteBox,
    CompoSuiteHollowBox,
    CompoSuitePlate,
    CompoSuiteDumbbell,
    PlateShelf,
    get_obstacle,
    get_goal_object,
    get_clutter_objects,
    CLUTTER,
    PRIMARY_COLORS,
)

import pathlib

DIR_PATH = pathlib.Path(__file__).parent.absolute()
ASSETS_PATH = pathlib.Path(__file__).parent.parent.parent.absolute()


# Available compositional elements
ROBOTS = ["Panda", "IIWA", "Jaco", "Gen3"]
OBJECTS = ["box", "hollow_box", "plate", "dumbbell"]
OBSTACLES = ["none", "object_wall", "object_door", "goal_wall"]
OBJECTIVES = ["pick_and_place", "push", "trash_can", "shelf"]
# CLUTTER is re-exported from objects.py for convenience.
# Values: ["none", "all_objects", "decoy_plates", "random"]

# Mapping from CompoSuite robot names to robosuite robot names
ROBOT_MAPPING = {
    "Panda": "Panda",
    "IIWA": "IIWA",
    "Jaco": "Jaco",
    "Gen3": "Kinova3",
}


def get_composuite_object(object_type: str, name: str = None, color: str = None,
                          plate_thickness: str = "thin"):
    """Factory function to create CompoSuite objects."""
    if name is None:
        name = f"composuite_{object_type}"

    object_classes = {
        "box": CompoSuiteBox,
        "hollow_box": CompoSuiteHollowBox,
        "plate": CompoSuitePlate,
        "dumbbell": CompoSuiteDumbbell,
    }

    if object_type not in object_classes:
        raise ValueError(f"Unknown object type: {object_type}. Available: {list(object_classes.keys())}")

    if object_type == "plate":
        return CompoSuitePlate(name=name, color=color, thickness=plate_thickness)
    return object_classes[object_type](name=name, color=color)


class CompoSuiteEnv(SingleArmEnv):
    """
    Compositional manipulation environment for multi-task RL.

    Each task is defined by a combination of (robot, object, obstacle, objective).
    The environment supports shaped rewards for RL training.

    Args:
        robot: Robot arm type ("Panda", "IIWA", "Jaco", "Gen3")
        object_type: Object to manipulate ("box", "hollow_box", "plate", "dumbbell")
        obstacle: Obstacle configuration ("none", "object_wall", "object_door", "goal_wall")
        objective: Task objective ("pick_and_place", "push", "trash_can", "shelf")
        use_shaped_reward: Whether to use staged shaped rewards (default: True)
        use_task_descriptor: Whether to include task descriptor in observations
        **kwargs: Additional arguments passed to SingleArmEnv
    """

    def __init__(
        self,
        robot: str = "Panda",
        object_type: str = "box",
        obstacle: str = "none",
        objective: str = "pick_and_place",
        clutter: str = "none",
        target_color: str = "random",
        # Curriculum knob: "thick" spawns the double-thickness plate
        # (composuite_plate_thick*.xml, 36 mm rim) whose side pinch is far
        # more tolerant; "thin" is the original 18 mm disc. Ignored for
        # non-plate objects.
        plate_thickness: str = "thin",
        use_shaped_reward: bool = True,
        use_task_descriptor: bool = True,
        robots="Panda",
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        initialization_noise="default",
        use_camera_obs=True,
        use_object_obs=True,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        horizon=500,  # CompoSuite uses 500 step episodes
        ignore_done=False,
        hard_reset=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mujoco",
        # When True, override the agentview camera to pull back (pos=[0.74,0,1.72],
        # fovy=52) so the larger CompoSuite table fits in frame. When False, leave
        # the scene XML default (pos=[0.5,0,1.35], default fovy ~45) so the framing
        # matches the LIBERO benchmark cameras that pi05_libero was trained on.
        use_composuite_agentview=True,
        **kwargs,
    ):
        self._use_composuite_agentview = use_composuite_agentview
        # Store compositional task configuration
        self.robot_type = robot
        self.object_type = object_type
        self.obstacle_type = obstacle
        self.objective_type = objective
        self.clutter_type = clutter
        self.plate_thickness = plate_thickness
        self.target_color_mode = target_color
        self.current_target_color = (
            target_color
            if target_color != "random"
            else np.random.choice(list(PRIMARY_COLORS))
        )
        self.use_shaped_reward = use_shaped_reward
        self.use_task_descriptor = use_task_descriptor

        # Validate configuration
        assert robot in ROBOTS, f"Unknown robot: {robot}. Available: {ROBOTS}"
        assert object_type in OBJECTS, f"Unknown object: {object_type}. Available: {OBJECTS}"
        assert obstacle in OBSTACLES, f"Unknown obstacle: {obstacle}. Available: {OBSTACLES}"
        assert objective in OBJECTIVES, f"Unknown objective: {objective}. Available: {OBJECTIVES}"
        assert clutter in CLUTTER, f"Unknown clutter: {clutter}. Available: {CLUTTER}"
        assert target_color == "random" or target_color in PRIMARY_COLORS, (
            f"Unknown target_color: {target_color}. Available: {['random', *PRIMARY_COLORS]}"
        )

        # Map CompoSuite robot name to robosuite robot name
        robosuite_robot = ROBOT_MAPPING.get(robot, robot)
        robots = robosuite_robot  # Override robots parameter

        # Task descriptor (multi-hot encoding of components)
        self._task_descriptor = self._create_task_descriptor()

        # Initialize reward function
        if use_shaped_reward:
            self.reward_fn = get_reward_function(objective)
        else:
            self.reward_fn = None

        # Table configuration
        self.table_full_size = (1.0, 1.2, 0.05)
        self.table_offset = (0, 0, 0.90)

        # Bin positions. In the agentview camera (+x toward camera, +y = screen left):
        #   left_bin  → screen left  (y > 0 world) — object spawn area
        #   right_bin → screen right (y < 0 world) — pick_and_place / push goal
        self.left_bin_pos = np.array([-0.15, 0.2, self.table_offset[2]])
        self.right_bin_pos = np.array([0.15, -0.2, self.table_offset[2]])

        # Plate task: the destination is the TOP of a second shelf placed
        # to the screen-left (+y) of the source shelf. Goal x is set to
        # where the Panda's horizontal-wrist workspace actually reaches
        # at this y (~ x = -0.15 with y = 0.28). Goal z is the second
        # shelf top (table_z + 0.120).
        if object_type == "plate":
            self.right_bin_pos = np.array(
                [-0.15, 0.28, self.table_offset[2] + 0.122]
            )
        self.current_goal_pos = self._default_goal_position()

        # Object storage
        self.composuite_object = None
        self.obstacle_object = None
        self.goal_object = None
        self.clutter_objects = []  # list of MovableDecoy
        self.clutter_slots = []    # parallel list of slot indices
        self.clutter_body_ids = [] # parallel list of body ids (filled in _setup_references)
        self.objects_dict = {}

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            mount_types="default",
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer=renderer,
            **kwargs,
        )

    def _create_task_descriptor(self) -> np.ndarray:
        """Create multi-hot task descriptor encoding the compositional elements."""
        # Create indices for each element type
        robot_idx = ROBOTS.index(self.robot_type)
        object_idx = OBJECTS.index(self.object_type)
        obstacle_idx = OBSTACLES.index(self.obstacle_type)
        objective_idx = OBJECTIVES.index(self.objective_type)
        clutter_idx = CLUTTER.index(self.clutter_type)

        # Create multi-hot encoding
        descriptor = np.zeros(
            len(ROBOTS) + len(OBJECTS) + len(OBSTACLES) + len(OBJECTIVES) + len(CLUTTER)
        )
        descriptor[robot_idx] = 1.0
        descriptor[len(ROBOTS) + object_idx] = 1.0
        descriptor[len(ROBOTS) + len(OBJECTS) + obstacle_idx] = 1.0
        descriptor[len(ROBOTS) + len(OBJECTS) + len(OBSTACLES) + objective_idx] = 1.0
        descriptor[
            len(ROBOTS) + len(OBJECTS) + len(OBSTACLES) + len(OBJECTIVES) + clutter_idx
        ] = 1.0

        return descriptor

    def _get_clutter_slot_positions(self) -> list:
        """Return a list of fixed (x, y, z) world positions for clutter slots.

        Slots are placed inside the central reachable, camera-visible table
        area. They are only used as a fallback when rejection sampling cannot
        find enough non-overlapping clutter positions.
        Each slot z sits on the table top.
        """
        table_z = self.table_offset[2]
        return [
            np.array([-0.24,  0.24, table_z]),
            np.array([-0.24, -0.24, table_z]),
            np.array([ 0.22,  0.20, table_z]),
            np.array([ 0.22, -0.20, table_z]),
        ]

    @staticmethod
    def _object_radius(obj, default: float = 0.06) -> float:
        """Return a conservative xy footprint radius for a robosuite object."""
        if obj is None:
            return default
        try:
            radius = obj.horizontal_radius
            if np.isscalar(radius):
                return float(radius)
            return float(np.linalg.norm(np.asarray(radius)[:2]))
        except Exception:
            return default

    def _goal_radius(self) -> float:
        if self.goal_object is not None:
            return self._object_radius(self.goal_object, default=0.12)
        if self.plate_shelf2_object is not None:
            return self._object_radius(self.plate_shelf2_object, default=0.08)
        return 0.10

    def _target_goal_clearance(self, target_radius: float) -> float:
        """Minimum xy distance between the target spawn and active goal.

        This must be stricter than the success detector, but not so strict
        that small feasible spawn regions are forced into invalid fallbacks.
        """
        if self.objective_type == "trash_can":
            return max(0.16, target_radius + self._goal_radius() + 0.02)
        if self.objective_type == "shelf":
            return max(0.15, target_radius + self._goal_radius() + 0.02)
        if self.objective_type in ["pick_and_place", "push"]:
            return max(0.16, target_radius + self._goal_radius() + 0.04)
        return target_radius + self._goal_radius() + 0.06

    def _agentview_cam_xy(self) -> np.ndarray:
        """XY of the agentview camera, matching the poses set in _load_model.

        Both cameras sit on the +x side at y=0 looking back toward the
        workspace, so the tall trash-can/shelf fixtures cast their occlusion
        shadow along this camera->goal ray.
        """
        if self._use_composuite_agentview:
            return np.array([0.74, 0.0])
        return np.array([0.8965773716836134, 0.0])

    def _target_occluded_by_goal(self, xy: np.ndarray) -> bool:
        """True if the target spawn is hidden behind the (tall) goal fixture
        from the agentview camera.

        The distance-only exclusion in _target_spawn_valid keeps the target a
        minimum distance from the goal but NOT out of its line-of-sight shadow,
        so for trash_can/shelf the object can legally land BEHIND the can/shelf
        where the policy cannot see it. Reject those: object beyond the goal
        along the camera ray AND within the fixture's lateral shadow.
        """
        try:
            cam = self._agentview_cam_xy()
            goal = np.asarray(self._get_goal_position()[:2])
        except Exception:
            return False
        v = goal - cam
        L = float(np.linalg.norm(v))
        if L < 1e-6:
            return False
        u = v / L
        rel = np.asarray(xy) - cam
        along = float(np.dot(rel, u))                   # along camera->goal ray
        perp = float(np.linalg.norm(rel - along * u))   # lateral offset from ray
        target_radius = self._object_radius(self.composuite_object)
        # The trash can is a large, tall bin -- give its shadow a wider margin
        # than the thin shelf. Treat objects level-with or behind the fixture
        # (along > L - target_radius) as occluded.
        margin = 0.10 if self.objective_type == "trash_can" else 0.04
        shadow_half = self._goal_radius() + target_radius + margin
        return along > L - target_radius and perp < shadow_half

    def _sample_clutter_positions(self, n: int) -> list:
        """Sample n random (x, y, table_z) positions on the table.

        Uses rejection sampling to keep clutter clear of the gripper start
        zone, the active goal, fixed obstacles, and previously placed clutter
        items. Falls back to fixed slots if rejection sampling fails to find
        n positions within the budget.
        """
        table_z = self.table_offset[2]

        # Sampling region: visible, Panda-reachable table area. Keep this
        # tighter than the camera frame so randomized clutter does not land
        # in corners the arm cannot practically use.
        x_lo, x_hi = -0.26, 0.26
        y_lo, y_hi = -0.28, 0.28
        clutter_radius = max(
            [self._object_radius(obj) for obj in self.clutter_objects]
            + [self._object_radius(self.composuite_object)]
        )
        goal_clearance = clutter_radius + self._goal_radius() + 0.08

        # Exclusion zones: list of (xy_center, radius). Anything inside
        # these circles is rejected so clutter does not block the active
        # goal, obstacle, or robot-base start lane.
        exclusions = []

        # Gripper rest / approach lane near the table centre.
        exclusions.append((np.array([0.0, 0.0]), 0.10))

        # Active goal position (right bin / trash can / shelf / plate dest).
        try:
            goal_xy = self._get_goal_position()[:2]
            exclusions.append((goal_xy, goal_clearance))
        except Exception:
            pass

        # Obstacle, if present.
        if self.obstacle_body_id is not None:
            try:
                obs_xy = self._get_obstacle_position()[:2]
                obstacle_radius = self._object_radius(self.obstacle_object, default=0.12)
                exclusions.append((obs_xy, clutter_radius + obstacle_radius + 0.04))
            except Exception:
                pass

        # Plate task uses a source shelf in front of the disc spawn — keep
        # clutter off it.
        if self.object_type == "plate":
            shelf_radius = self._object_radius(self.plate_shelf_object, default=0.08)
            exclusions.append((np.array([0.015, 0.09]), clutter_radius + shelf_radius + 0.04))

        min_sep = 2.0 * clutter_radius + 0.04  # minimum separation between clutter items.
        positions = []
        attempts = 0
        max_attempts = 1000 * max(n, 1)
        while len(positions) < n and attempts < max_attempts:
            attempts += 1
            x = float(np.random.uniform(x_lo, x_hi))
            y = float(np.random.uniform(y_lo, y_hi))
            xy = np.array([x, y])
            if any(np.linalg.norm(xy - c) < r for c, r in exclusions):
                continue
            if any(np.linalg.norm(xy - p[:2]) < min_sep for p in positions):
                continue
            positions.append(np.array([x, y, table_z]))

        if len(positions) < n:
            # Fall back to fixed slots for any positions we couldn't sample.
            slots = self._get_clutter_slot_positions()
            for slot_idx in range(n - len(positions)):
                placed = False
                for slot in slots:
                    xy = slot[:2]
                    if any(np.linalg.norm(xy - c) < r for c, r in exclusions):
                        continue
                    if any(np.linalg.norm(xy - p[:2]) < min_sep for p in positions):
                        continue
                    positions.append(slot.copy())
                    placed = True
                    break
                if not placed:
                    best_pos = None
                    best_score = -np.inf
                    for _ in range(2000):
                        x = float(np.random.uniform(x_lo, x_hi))
                        y = float(np.random.uniform(y_lo, y_hi))
                        xy = np.array([x, y])
                        exclusion_gap = min(
                            [np.linalg.norm(xy - c) - r for c, r in exclusions]
                            or [np.inf]
                        )
                        sep_gap = min(
                            [np.linalg.norm(xy - p[:2]) - min_sep for p in positions]
                            or [np.inf]
                        )
                        score = min(exclusion_gap, sep_gap)
                        if score > best_score:
                            best_score = score
                            best_pos = np.array([x, y, table_z])
                        if any(np.linalg.norm(xy - c) < r for c, r in exclusions):
                            continue
                        if any(np.linalg.norm(xy - p[:2]) < min_sep for p in positions):
                            continue
                        positions.append(np.array([x, y, table_z]))
                        break
                    if len(positions) < n and best_pos is not None:
                        positions.append(best_pos)

        return positions

    def _target_spawn_valid(self, pos: np.ndarray) -> bool:
        """Reject target spawns too close to goals, obstacles, clutter, or robot center."""
        xy = np.array(pos[:2])
        target_radius = self._object_radius(self.composuite_object)
        exclusions = [(np.array([0.0, 0.0]), 0.12)]
        if self.object_type == "plate" and self.objective_type == "pick_and_place":
            # The plate source shelf is a tall static fixture. Keep it well
            # clear of the Panda reset wrist / forearm lane; otherwise broad
            # source sampling can spawn the shelf intersecting the arm before
            # the first controller action.
            exclusions.extend(
                [
                    (np.array([-0.22, 0.02]), 0.18),
                    (np.array([-0.08, 0.00]), 0.10),
                    (np.array([0.08, -0.02]), 0.09),
                ]
            )
            try:
                goal_y = float(self._get_goal_position()[1])
                # Negative-y source starts are not reachable with the current
                # plate side-grasp controller. For right-side goal demos, keep
                # the source in the proven central/left pickup pocket and vary
                # the second stand to a modest negative-y band.
                if goal_y > 0 and xy[1] < 0.04:
                    return False
                if goal_y < 0 and not (0.04 <= xy[1] <= 0.16):
                    return False
            except Exception:
                pass
        try:
            exclusions.append((self._get_goal_position()[:2], self._target_goal_clearance(target_radius)))
        except Exception:
            pass
        if self.obstacle_body_id is not None:
            try:
                obstacle_radius = self._object_radius(self.obstacle_object, default=0.12)
                exclusions.append((self._get_obstacle_position()[:2], target_radius + obstacle_radius + 0.04))
            except Exception:
                pass
        for body_id, decoy in zip(self.clutter_body_ids, self.clutter_objects):
            try:
                decoy_radius = self._object_radius(decoy)
                exclusions.append((self.sim.data.body_xpos[body_id][:2], target_radius + decoy_radius + 0.04))
            except Exception:
                pass
        if any(np.linalg.norm(xy - center) < radius for center, radius in exclusions):
            return False
        # Tall goal fixtures (trash can, shelf) can occlude a target that is at a
        # valid distance but behind them from the camera -- reject those so the
        # policy is never asked to manipulate an object it cannot see.
        if self.objective_type in ("trash_can", "shelf") and self._target_occluded_by_goal(xy):
            return False
        return True

    def _sample_goal_position(self) -> np.ndarray:
        """Sample a reachable, visible goal pose for the active objective."""
        table_z = self.table_offset[2]
        if self.object_type == "plate" and self.objective_type == "pick_and_place":
            # Side-grasp plate placement keeps a horizontal wrist throughout
            # and the scripted controller's +y carry direction requires
            # dest_y > source_y. With the elevated LIBERO camera (cam_z=1.85
            # for CompoSuite's z=0.9 table), the workspace at y up to ~0.32
            # stays in the frame.
            shelf_top_z = table_z + 0.122
            x_range = (-0.22, -0.06)
            y_range = (0.22, 0.32)
            src_x_min, src_x_max = -0.08, 0.08
            src_y_min, src_y_max = 0.02, 0.18
            min_sep = 0.085
            for _ in range(50):
                dx = np.random.uniform(*x_range)
                dy = np.random.uniform(*y_range)
                cx = np.clip(dx, src_x_min, src_x_max)
                cy = np.clip(dy, src_y_min, src_y_max)
                if np.hypot(dx - cx, dy - cy) >= min_sep:
                    return np.array([dx, dy, shelf_top_z])
            # Rejection budget exhausted: fall back to the original fixed pose.
            return self._default_goal_position()
        if self.object_type == "plate" and self.objective_type == "trash_can":
            # Fair compositional probe: put the trash can in the SAME screen-left
            # (+y) destination region as the trained pick_and_place shelf, but at
            # table level (the can sits on the table). The learned +y carry motion
            # then delivers the plate toward the trash can instead of a second shelf.
            # The can is a TALL container (unlike the flat shelf), so the region is
            # nudged further +y (to the arm's actual delivery point) so the wrist
            # reaches toward the can rather than clipping it mid-carry.
            x_range = (-0.22, -0.06)
            y_range = (0.33, 0.43)
            src_x_min, src_x_max = -0.08, 0.08
            src_y_min, src_y_max = 0.02, 0.18
            min_sep = 0.085
            for _ in range(50):
                dx = np.random.uniform(*x_range)
                dy = np.random.uniform(*y_range)
                cx = np.clip(dx, src_x_min, src_x_max)
                cy = np.clip(dy, src_y_min, src_y_max)
                if np.hypot(dx - cx, dy - cy) >= min_sep:
                    return np.array([dx, dy, table_z])
            return np.array([-0.15, 0.38, table_z])
        if self.objective_type in ["pick_and_place", "push"]:
            z = self.right_bin_pos[2]
            x_range = (0.06, 0.22)
            y_range = (-0.24, 0.08)
        elif self.objective_type == "trash_can":
            z = table_z
            x_range = (0.06, 0.22)
            y_range = (-0.18, 0.16)
        elif self.objective_type == "shelf":
            z = table_z
            x_range = (-0.08, 0.16)
            y_range = (0.18, 0.28)
        else:
            return self._default_goal_position()

        exclusions = [(np.array([0.0, 0.0]), 0.12)]
        if self.obstacle_body_id is not None:
            try:
                exclusions.append((self._get_obstacle_position()[:2], 0.14))
            except Exception:
                pass

        goal_radius = self._goal_radius()
        for _ in range(100):
            xy = np.array([
                np.random.uniform(*x_range),
                np.random.uniform(*y_range),
            ])
            if any(np.linalg.norm(xy - center) < radius for center, radius in exclusions):
                continue
            if self.obstacle_body_id is not None:
                try:
                    obs_radius = self._object_radius(self.obstacle_object, default=0.12)
                    if np.linalg.norm(xy - self._get_obstacle_position()[:2]) < goal_radius + obs_radius + 0.04:
                        continue
                except Exception:
                    pass
            return np.array([xy[0], xy[1], z])
        fallback = self._default_goal_position()
        return fallback.copy()

    def _get_obstacle_position(self) -> np.ndarray:
        """Get the fixed position for the obstacle based on type."""
        table_z = self.table_offset[2]

        if self.obstacle_type == "object_wall":
            # Wall between the reset gripper lane and the object spawn area.
            # The arm must route around or over this wall to reach the box.
            return np.array([0.0, -0.02, table_z])

        elif self.obstacle_type == "object_door":
            # Doorway between the reset gripper lane and the object spawn area.
            # The opening is centred near the object x-position so the arm must
            # thread through it to reach the box.
            return np.array([0.0, -0.02, table_z])

        elif self.obstacle_type == "goal_wall":
            # Wall between left bin (object) and right bin (goal)
            # Left bin at x~-0.15, right bin at x~0.15
            # Place wall at x=0 to force lifting over
            return np.array([0.0, 0.0, table_z])

        else:
            # Default position (should not reach here)
            return np.array([0.0, 0.0, table_z])

    def _default_goal_position(self) -> np.ndarray:
        if self.objective_type in ["pick_and_place", "push"]:
            # Use right bin for pick_and_place and push
            return self.right_bin_pos.copy()
        elif self.objective_type == "trash_can":
            # Trash can position (right side, near back)
            return np.array([0.15, 0.0, self.table_offset[2]])
        elif self.objective_type == "shelf":
            # Shelf position: moved to the side so the arm must rotate ~90 deg
            # from the front-left pickup region (object spawn at x~-0.15, y~-0.2)
            # to reach it, instead of reaching straight forward.
            return np.array([0.05, 0.30, self.table_offset[2]])
        else:
            return self.right_bin_pos.copy()

    def _get_goal_position(self) -> np.ndarray:
        return self.current_goal_pos.copy()

    @property
    def task_descriptor(self) -> np.ndarray:
        """Return the multi-hot task descriptor."""
        return self._task_descriptor.copy()

    @property
    def task_name(self) -> str:
        """Return human-readable task name."""
        return (
            f"{self.robot_type}_{self.object_type}_{self.obstacle_type}"
            f"_{self.objective_type}_{self.clutter_type}"
        )

    def seed(self, seed):
        """Set random seed for reproducibility."""
        np.random.seed(seed)
        if self.target_color_mode != "random":
            self.current_target_color = self.target_color_mode

    def _apply_target_color(self):
        """Color the active target with the selected primary color."""
        rgba = np.array(PRIMARY_COLORS[self.current_target_color])
        for geom_id, body_id in enumerate(self.sim.model.geom_bodyid):
            if body_id == self.obj_body_id and self.sim.model.geom_group[geom_id] == 1:
                self.sim.model.geom_rgba[geom_id] = rgba
                mat_id = self.sim.model.geom_matid[geom_id]
                if mat_id >= 0:
                    self.sim.model.mat_rgba[mat_id] = rgba

    def _load_model(self):
        """Load the MuJoCo model with arena, robot, and objects."""
        super()._load_model()

        # Set up robot position
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        # Create table arena
        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=(0.6, 0.005, 0.0001),
            table_offset=self.table_offset,
            xml=os.path.join(
                str(ASSETS_PATH),
                "assets/scenes/libero_tabletop_base_style.xml",
            ),
        )
        mujoco_arena.set_origin([0, 0, 0])

        # Set up camera. The pulled-back composuite-original agentview is only
        # used when explicitly opted into. Otherwise mimic the pi05_libero
        # training POV: libero_object/libero_goal/etc. use the
        # Libero_Floor_Manipulation problem class which overrides agentview
        # to pos=[0.897, 0, 0.65], quat=[0.618, 0.343, 0.343, 0.618]
        # with workspace on the floor (z=0). CompoSuite's workspace surface
        # is the table top at z = table_offset_z + table_half_thickness, so
        # we shift the camera up by that workspace_z to keep the same
        # camera-to-workspace geometry pi05_libero was trained on.
        if self._use_composuite_agentview:
            mujoco_arena.set_camera(
                camera_name="agentview",
                pos=[0.74, 0.0, 1.72],
                quat=[0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349],
            )
        else:
            workspace_z = self.table_offset[2] + self.table_full_size[2] / 2
            mujoco_arena.set_camera(
                camera_name="agentview",
                pos=[0.8965773716836134, 0.0, 0.65 + workspace_z],
                quat=[0.6182166934013367, 0.3432307541370392, 0.3432314395904541, 0.6182177066802979],
            )
        mujoco_arena.set_camera(
            camera_name="frontview",
            pos=[1.0, 0.0, 1.48],
            quat=[0.56, 0.43, 0.43, 0.56],
        )

        # Create the graspable object
        self.composuite_object = get_composuite_object(
            self.object_type, color=self.current_target_color,
            plate_thickness=self.plate_thickness,
        )
        self.objects_dict[self.composuite_object.name] = self.composuite_object

        # Create obstacle if specified
        self.obstacle_object = get_obstacle(self.obstacle_type)
        mujoco_objects = [self.composuite_object]

        if self.obstacle_object is not None:
            self.objects_dict[self.obstacle_object.name] = self.obstacle_object
            mujoco_objects.append(self.obstacle_object)

        # Create goal object if needed (target_bin for pick_and_place,
        # trash_can, shelf). Plate pick-and-place uses its own destination
        # shelf fixture, so it skips the standard target_bin. Plate trash-can
        # and shelf tasks still use the real trash can / shelf goal objects.
        if self.objective_type == "pick_and_place" and self.object_type == "plate":
            self.goal_object = None
        else:
            self.goal_object = get_goal_object(self.objective_type)
        if self.goal_object is not None:
            self.objects_dict[self.goal_object.name] = self.goal_object
            mujoco_objects.append(self.goal_object)

        # Plate pick-and-place uses a pair of static shelf-edge fixtures: one
        # source support for side-grasp pickup and one destination support.
        # Plate pick-and-place uses a source + destination shelf. The trash-can
        # plate probe keeps the SAME source shelf (so the plate starts on a shelf
        # for the trained side-grasp) but replaces the destination shelf with the
        # trash can at the same screen-left (+y) location (see _sample_goal_position).
        self.plate_shelf_object = None
        self.plate_shelf2_object = None
        if self.object_type == "plate" and self.objective_type == "pick_and_place":
            self.plate_shelf_object = PlateShelf(name="plate_shelf")
            self.objects_dict[self.plate_shelf_object.name] = self.plate_shelf_object
            mujoco_objects.append(self.plate_shelf_object)
            self.plate_shelf2_object = PlateShelf(name="plate_shelf2")
            self.objects_dict[self.plate_shelf2_object.name] = self.plate_shelf2_object
            mujoco_objects.append(self.plate_shelf2_object)
        elif self.object_type == "plate" and self.objective_type == "trash_can":
            self.plate_shelf_object = PlateShelf(name="plate_shelf")
            self.objects_dict[self.plate_shelf_object.name] = self.plate_shelf_object
            mujoco_objects.append(self.plate_shelf_object)

        # Create clutter (movable distractor) objects.
        self.clutter_objects = []
        self.clutter_slots = []
        for decoy, slot_idx in get_clutter_objects(
            self.clutter_type, self.object_type, self.current_target_color
        ):
            self.objects_dict[decoy.name] = decoy
            mujoco_objects.append(decoy)
            self.clutter_objects.append(decoy)
            self.clutter_slots.append(slot_idx)

        # Set up object placement sampler (left bin region).
        # rotation=0 keeps the object's body frame aligned with the world,
        # which matters for asymmetric objects (e.g. the plate disc that
        # cantilevers off one face of its shelf support).
        # The plate task uses a SEPARATE placement region directly in front
        # of the robot so the arm can pull the disc straight off the shelf
        # in -x with all joints near their neutral straight-forward pose
        # (no large wrist re-orientation needed). The y centre is biased
        # +0.045 m from the base centreline because the Panda's natural
        # joint configuration with the wrist rotated to horizontal-forward
        # places the gripper site ~4-5 cm to +y of the base centreline;
        # spawning the disc there lets the arm grasp without an OSC y-bias.
        if self.object_type == "plate":
            # Spawn disc inside the Panda's natural reach pocket for the
            # horizontal-forward wrist pose. The elevated LIBERO camera
            # used by this env (cam_z=1.85 for the z=0.9 CompoSuite table)
            # keeps the full source+dest band visible.
            placement_x = [-0.08, 0.08]
            placement_y = [0.02, 0.18]
        elif self.obstacle_type in ["object_wall", "object_door"]:
            # Obstacle demos are easiest to read when the barrier and object
            # share the camera centerline, with the object set back behind
            # the barrier so the arm has to reach around or through.
            placement_x = [0.05, 0.22]
            placement_y = [-0.18, 0.10]
        else:
            placement_x = [-0.26, 0.22]
            placement_y = [-0.26, 0.24]
        self.placement_initializer = UniformRandomSampler(
            name="ObjectSampler",
            mujoco_objects=self.composuite_object,
            x_range=placement_x,
            y_range=placement_y,
            rotation=0.0,
            rotation_axis="z",
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=True,
            reference_pos=self.table_offset,
            z_offset=0.01,
        )

        # Create the manipulation task
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=mujoco_objects,
        )

    def _setup_references(self):
        """Set up references to important simulation components."""
        super()._setup_references()

        # Object body reference
        self.obj_body_id = self.sim.model.body_name2id(self.composuite_object.root_body)

        # Obstacle body reference (if obstacle exists)
        self.obstacle_body_id = None
        if self.obstacle_object is not None:
            self.obstacle_body_id = self.sim.model.body_name2id(self.obstacle_object.root_body)

        # Goal object body reference (if goal object exists)
        self.goal_body_id = None
        if self.goal_object is not None:
            self.goal_body_id = self.sim.model.body_name2id(self.goal_object.root_body)

        # Plate-shelf static fixture body reference (plate task only)
        self.plate_shelf_body_id = None
        if self.plate_shelf_object is not None:
            self.plate_shelf_body_id = self.sim.model.body_name2id(
                self.plate_shelf_object.root_body
            )
        # Second shelf (destination) body reference.
        self.plate_shelf2_body_id = None
        if self.plate_shelf2_object is not None:
            self.plate_shelf2_body_id = self.sim.model.body_name2id(
                self.plate_shelf2_object.root_body
            )

        # Clutter body references (parallel to self.clutter_objects).
        self.clutter_body_ids = [
            self.sim.model.body_name2id(decoy.root_body)
            for decoy in self.clutter_objects
        ]

        # Give agentview a little more breathing room so randomized objects
        # near the visible-table boundary still appear in rollout videos.
        # Skipped when use_composuite_agentview=False so LIBERO-trained policies
        # see the framing they were trained on.
        if self._use_composuite_agentview:
            try:
                agentview_id = self.sim.model.camera_name2id("agentview")
                self.sim.model.cam_fovy[agentview_id] = 52.0
            except Exception:
                pass

    def _setup_observables(self):
        """Set up observables for the environment."""
        observables = super()._setup_observables()

        # Enable robot joint positions
        observables["robot0_joint_pos"]._active = True

        pf = self.robots[0].robot_model.naming_prefix

        # Object position sensor
        @sensor(modality="object")
        def object_pos(obs_cache):
            return np.array(self.sim.data.body_xpos[self.obj_body_id])

        # Object orientation sensor
        @sensor(modality="object")
        def object_quat(obs_cache):
            return T.convert_quat(self.sim.data.body_xquat[self.obj_body_id], to="xyzw")

        # Object to end-effector position
        @sensor(modality="object")
        def object_to_eef_pos(obs_cache):
            if f"{pf}eef_pos" not in obs_cache:
                return np.zeros(3)
            return obs_cache["object_pos"] - obs_cache[f"{pf}eef_pos"]

        # Goal position sensor
        @sensor(modality="object")
        def goal_pos(obs_cache):
            return self._get_goal_position()

        # Object to goal position
        @sensor(modality="object")
        def object_to_goal_pos(obs_cache):
            if "object_pos" not in obs_cache:
                return np.zeros(3)
            return self._get_goal_position() - obs_cache["object_pos"]

        # Task descriptor sensor
        @sensor(modality="task")
        def task_descriptor(obs_cache):
            return self._task_descriptor.copy()

        sensors = [object_pos, object_quat, object_to_eef_pos, goal_pos, object_to_goal_pos]
        names = ["object_pos", "object_quat", "object_to_eef_pos", "goal_pos", "object_to_goal_pos"]

        if self.use_task_descriptor:
            sensors.append(task_descriptor)
            names.append("task_descriptor")

        for name, s in zip(names, sensors):
            observables[name] = Observable(name=name, sensor=s, sampling_rate=self.control_freq)

        return observables

    def _reset_internal(self):
        """Reset the simulation internal state."""
        super()._reset_internal()

        # Reset reward function
        if self.reward_fn is not None:
            self.reward_fn.reset()

        self._apply_target_color()
        self.current_goal_pos = self._sample_goal_position()

        # Position obstacle (static body, modify model directly)
        if self.obstacle_body_id is not None:
            obstacle_pos = self._get_obstacle_position()
            self.sim.model.body_pos[self.obstacle_body_id] = obstacle_pos

        # Position goal object (trash_can, shelf) if it exists
        if self.goal_body_id is not None:
            goal_obj_pos = self._get_goal_position()
            self.sim.model.body_pos[self.goal_body_id] = goal_obj_pos

        # Position clutter bodies. Slots are sampled at random on the table
        # per-reset so the policy cannot rely on a fixed clutter layout. Each
        # decoy is lifted by -bottom_offset[2] so its physical bottom rests on
        # the table top. Because clutter is free-jointed, placement must be
        # written through qpos rather than model.body_pos; otherwise the
        # objects are effectively anchored to their model-frame body pose.
        if self.clutter_body_ids:
            slot_positions = self._sample_clutter_positions(len(self.clutter_body_ids))
            for decoy, pos in zip(self.clutter_objects, slot_positions):
                pos = pos.copy()
                try:
                    z_lift = -float(decoy.bottom_offset[2])
                except Exception:
                    z_lift = 0.0
                pos[2] += z_lift
                self.sim.data.set_joint_qpos(
                    decoy.joints[-1],
                    np.concatenate([pos, np.array([1.0, 0.0, 0.0, 0.0])]),
                )
                qvel_addr = self.sim.model.get_joint_qvel_addr(decoy.joints[-1])
                if isinstance(qvel_addr, tuple):
                    self.sim.data.qvel[qvel_addr[0] : qvel_addr[1]] = 0.0
                else:
                    self.sim.data.qvel[qvel_addr] = 0.0

            # Refresh body positions so target sampling can avoid the actual
            # movable clutter layout from this reset.
            self.sim.forward()

        # Sample new object placement
        if not self.deterministic_reset:
            object_placements = None
            for goal_attempt in range(25):
                if goal_attempt:
                    self.current_goal_pos = self._sample_goal_position()
                    if self.goal_body_id is not None:
                        self.sim.model.body_pos[self.goal_body_id] = self._get_goal_position()
                    self.sim.forward()
                for _ in range(1000):
                    candidate = self.placement_initializer.sample()
                    obj_pos, _, _ = next(iter(candidate.values()))
                    if self._target_spawn_valid(np.array(obj_pos)):
                        object_placements = candidate
                        break
                if object_placements is not None:
                    break
            if object_placements is None:
                raise RuntimeError(
                    "Failed to sample a valid target spawn clear of the active goal, "
                    "obstacles, and clutter."
                )
            for obj_pos, obj_quat, obj in object_placements.values():
                obj_pos = np.array(obj_pos)
                obj_quat = np.array(obj_quat)

                # Plate task: position the static shelf so the disc
                # overhangs its -y edge, and drop the disc onto the
                # shelf top with a tiny clearance so it settles.
                if (
                    self.plate_shelf_body_id is not None
                    and obj is self.composuite_object
                ):
                    table_z = self.table_offset[2]
                    # Shelf box: half-extents (0.040, 0.045, 0.060), body
                    # origin centred. Disc r=0.060.
                    # Plate is placed in front of the robot (centred on the
                    # table x-axis). The shelf sits on the +x side of the
                    # disc so the disc cantilevers in -x toward the robot;
                    # the arm grabs the front rim and pulls straight back
                    # in -x to slide the disc off the shelf, all with
                    # joints near their neutral straight-forward pose.
                    #
                    # Goal: disc(-x) - shelf(-x) = -overhang
                    #   (disc_x - 0.060) - (shelf_x - 0.040) = -overhang
                    #   shelf_x = disc_x + 0.040 - 0.060 + overhang
                    overhang = 0.040
                    shelf_half_z = 0.060
                    shelf_top_z = table_z + 2.0 * shelf_half_z  # 0.120 above table
                    shelf_x_offset = 0.040 - 0.060 + overhang   # +0.015
                    self.sim.model.body_pos[self.plate_shelf_body_id] = np.array(
                        [obj_pos[0] + shelf_x_offset, obj_pos[1], table_z]
                    )
                    # Drop the disc just above the shelf top so it rests on it.
                    obj_pos[2] = shelf_top_z + 0.002

                    # Place the SECOND shelf (destination). Position it on
                    # the screen-left side (+y) of the source shelf, well
                    # clear in y so the gripper can lower the disc onto
                    # its top without colliding with the first shelf.
                    if self.plate_shelf2_body_id is not None:
                        shelf2_xy = self._get_goal_position()[:2]
                        self.sim.model.body_pos[self.plate_shelf2_body_id] = np.array(
                            [shelf2_xy[0], shelf2_xy[1], table_z]
                        )

                self.sim.data.set_joint_qpos(
                    obj.joints[-1],
                    np.concatenate([obj_pos, obj_quat]),
                )

        # Forward simulation to update positions
        self.sim.forward()

        # Dumbbell spawn validity: a large fraction of raw spawns tip over
        # during the first settle steps with NO contact (the placement drop
        # bounces the narrow bottom disc). A fallen dumbbell poses a different
        # manipulation problem than the intended upright bar grasp, so treat
        # tipped spawns as invalid and resample — mirroring the target-spawn
        # validity loop above. Robot joint state is snapshotted around each
        # settle burst because stepping physics lets the unactuated arm sag.
        if (
            getattr(self, "object_type", None) == "dumbbell"
            and not self.deterministic_reset
        ):
            joint_name = self.composuite_object.joints[-1]
            robot_qpos_idx = self.robots[0]._ref_joint_pos_indexes
            robot_qvel_idx = self.robots[0]._ref_joint_vel_indexes
            robot_qpos = np.array(self.sim.data.qpos[robot_qpos_idx])
            qvel_addr0 = self.sim.model.get_joint_qvel_addr(joint_name)
            for _spawn_try in range(20):
                # Settle in bursts; accept when the object reads upright on
                # TWO consecutive bursts (60 steps apart). Do not demand near-
                # zero qvel: MuJoCo contact jitter keeps a resting cylinder's
                # qvel noisy indefinitely, and requiring stillness made this
                # loop discard perfectly good spawns 20 times in a row and
                # exit on an unsettled resample (G1 attempt 10 logs).
                upright_streak = 0
                up_z, ang_speed = -1.0, float("inf")
                for _burst in range(6):
                    for _ in range(60):
                        self.sim.step()
                    self.sim.data.qpos[robot_qpos_idx] = robot_qpos
                    self.sim.data.qvel[robot_qvel_idx] = 0.0
                    self.sim.forward()
                    xq = self.sim.data.body_xquat[self.obj_body_id]  # (w,x,y,z)
                    up_z = 1.0 - 2.0 * (float(xq[1]) ** 2 + float(xq[2]) ** 2)
                    if isinstance(qvel_addr0, tuple):
                        qv = self.sim.data.qvel[qvel_addr0[0] : qvel_addr0[1]]
                        ang_speed = float(np.linalg.norm(qv[3:6])) if len(qv) >= 6 else 0.0
                    else:
                        ang_speed = 0.0
                    if up_z > 0.995 and ang_speed < 0.5:
                        upright_streak += 1
                        if upright_streak >= 2:
                            break
                    else:
                        upright_streak = 0
                    if up_z < 0.7:
                        break  # already fallen, no point settling further
                logging.info(
                    "dumbbell spawn check try=%d up_z=%.3f ang=%.3f streak=%d",
                    _spawn_try, up_z, ang_speed, upright_streak,
                )
                if upright_streak >= 2:
                    break
                candidate = None
                for _ in range(1000):
                    c = self.placement_initializer.sample()
                    p, _, _ = next(iter(c.values()))
                    if self._target_spawn_valid(np.array(p)):
                        candidate = c
                        break
                if candidate is None:
                    break
                p, q, _obj = next(iter(candidate.values()))
                self.sim.data.set_joint_qpos(
                    joint_name, np.concatenate([np.array(p), np.array(q)])
                )
                qvel_addr = self.sim.model.get_joint_qvel_addr(joint_name)
                if isinstance(qvel_addr, tuple):
                    self.sim.data.qvel[qvel_addr[0] : qvel_addr[1]] = 0.0
                else:
                    self.sim.data.qvel[qvel_addr] = 0.0
                self.sim.forward()

    def _get_env_state(self) -> Dict:
        """Get current environment state for reward computation."""
        # Use gripper prefix for site lookup
        gripper_site_id = self.sim.model.site_name2id("gripper0_grip_site")
        gripper_pos = self.sim.data.site_xpos[gripper_site_id]

        object_pos = np.array(self.sim.data.body_xpos[self.obj_body_id])

        # Check if object is grasped (simple heuristic based on gripper-object distance)
        gripper_to_object = np.linalg.norm(gripper_pos - object_pos)
        gripper_closed = self._check_grasp()
        object_grasped = gripper_closed and gripper_to_object < 0.05

        return {
            "gripper_pos": gripper_pos.copy(),
            "gripper_closed": gripper_closed,
            "object_pos": object_pos.copy(),
            "object_grasped": object_grasped,
            "goal_pos": self._get_goal_position(),
            "table_height": self.table_offset[2],
        }

    def _check_grasp(self) -> bool:
        """Check if the gripper is in a grasping configuration."""
        gripper_qpos = self.sim.data.qpos[self.robots[0]._ref_gripper_joint_pos_indexes]
        # For Panda gripper, closed when joint positions are small
        return np.mean(gripper_qpos) < 0.02

    def reward(self, action=None) -> float:
        """
        Compute reward for the current state.

        If use_shaped_reward is True, returns staged shaped reward.
        Otherwise, returns sparse reward (+1 on success).
        """
        if self.use_shaped_reward and self.reward_fn is not None:
            env_state = self._get_env_state()
            reward, self._reward_info = self.reward_fn.compute_reward(env_state)
            return reward
        else:
            # Sparse reward
            return 1.0 if self._check_success() else 0.0

    def _check_success(self) -> bool:
        """Check if the task objective is achieved."""
        object_pos = np.array(self.sim.data.body_xpos[self.obj_body_id])

        if self.objective_type == "pick_and_place":
            goal_pos = self._get_goal_position()
            # Plate task: tighter z tolerance so success only fires when
            # the disc is actually settled on the destination shelf top
            # (not while being carried at higher altitude).
            if self.object_type == "plate":
                in_goal_region = np.linalg.norm(object_pos[:2] - goal_pos[:2]) < 0.1
                z_tol = 0.025
                try:
                    eef_site_id = self.sim.model.site_name2id("gripper0_grip_site")
                    eef_pos = np.array(self.sim.data.site_xpos[eef_site_id])
                    eef_clear = (
                        np.linalg.norm(eef_pos[:2] - object_pos[:2]) > 0.09
                        or eef_pos[2] > object_pos[2] + 0.09
                    )
                except Exception:
                    eef_clear = True
            else:
                # The pick-and-place goal is a square tray with ~0.10 m
                # half-extents, so use the actual randomized tray pose and a
                # square footprint check instead of the old fixed bin center.
                xy_delta = np.abs(object_pos[:2] - goal_pos[:2])
                in_goal_region = np.all(xy_delta < 0.105)
                z_tol = 0.06
                eef_clear = True
            at_goal_height = abs(object_pos[2] - goal_pos[2]) < z_tol
            return in_goal_region and at_goal_height and eef_clear

        elif self.objective_type == "push":
            # Object at goal position (on table surface)
            goal_pos = self._get_goal_position()
            in_goal_region = np.linalg.norm(object_pos[:2] - goal_pos[:2]) < 0.1
            on_table = abs(object_pos[2] - self.table_offset[2]) < 0.05
            return in_goal_region and on_table

        elif self.objective_type == "trash_can":
            # Object dropped into trash can: xy near can opening, below rim height.
            # Mirrors TrashCanReward (approach_threshold=0.08, rim ~table+0.15).
            goal_pos = self._get_goal_position()
            in_can_xy = np.linalg.norm(object_pos[:2] - goal_pos[:2]) < 0.08
            below_rim = object_pos[2] < self.table_offset[2] + 0.15
            return in_can_xy and below_rim

        elif self.objective_type == "shelf":
            # Object placed on shelf: xy aligned with shelf, z above shelf top.
            # Shelf top surface is at table_z + 0.17 (geom_pos 0.16 + half-height 0.01).
            # ShelfReward used 0.16 which targets the underside; check that the object
            # is resting on or near the top surface instead.
            goal_pos = self._get_goal_position()
            shelf_top = self.table_offset[2] + 0.17
            aligned = np.linalg.norm(object_pos[:2] - goal_pos[:2]) < 0.06
            on_shelf = (object_pos[2] > shelf_top - 0.01) and (object_pos[2] < shelf_top + 0.10)
            return aligned and on_shelf

        return False

    def step(self, action):
        """Take a step in the environment."""
        obs, reward, done, info = super().step(action)

        # Add reward info to info dict
        if hasattr(self, "_reward_info"):
            info.update(self._reward_info)

        # Check for success
        success = self._check_success()
        info["success"] = success

        # Check for early termination (push objective - illegal lift)
        if self.objective_type == "push" and hasattr(self, "_reward_info"):
            if self._reward_info.get("terminated", False):
                done = True
                info["terminated_reason"] = "illegal_lift"

        return obs, reward, done or (success and not self.ignore_done), info

    @property
    def action_spec(self):
        """Return action specification."""
        return super().action_spec

    @property
    def action_dim(self):
        """Return action dimension."""
        return super().action_dim
