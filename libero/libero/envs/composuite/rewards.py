"""
Staged reward functions for CompoSuite objectives.

Each objective has a sequence of reward stages that guide learning:
- pick_and_place: reach -> grasp -> lift -> approach -> lower -> success
- push: reach -> grasp -> approach -> success (no lift stage)
- trash_can: reach -> grasp -> lift -> approach -> drop -> success
- shelf: reach -> grasp -> lift -> align -> approach -> success

Based on: "CompoSuite: A Compositional Reinforcement Learning Benchmark"
(Mendez et al., 2022)
"""

import numpy as np
from typing import Dict, Tuple, Optional


class StagedReward:
    """Base class for staged reward computation."""

    def __init__(self, max_reward: float = 1.0):
        self.max_reward = max_reward
        self.stages_completed = set()

    def reset(self):
        """Reset stage tracking for new episode."""
        self.stages_completed = set()

    def compute_reward(self, env_state: Dict) -> Tuple[float, Dict]:
        """Compute reward based on current environment state."""
        raise NotImplementedError


class PickAndPlaceReward(StagedReward):
    """
    Staged rewards for pick-and-place objective.

    Stages:
    1. Reach: Reward for reducing gripper-to-object distance
    2. Grasp: Binary reward for grasping the object
    3. Lift: Reward for lifting the object above a threshold
    4. Approach: Reward for moving object toward the goal bin
    5. Lower: Reward for lowering object into the bin
    6. Success: Binary reward for task completion
    """

    def __init__(
        self,
        reach_threshold: float = 0.02,
        lift_height: float = 0.1,
        approach_threshold: float = 0.05,
        max_reward: float = 1.0,
    ):
        super().__init__(max_reward)
        self.reach_threshold = reach_threshold
        self.lift_height = lift_height
        self.approach_threshold = approach_threshold

        # Reward weights for each stage (sum to max_reward)
        self.weights = {
            "reach": 0.1,
            "grasp": 0.1,
            "lift": 0.15,
            "approach": 0.25,
            "lower": 0.15,
            "success": 0.25,
        }

    def compute_reward(self, env_state: Dict) -> Tuple[float, Dict]:
        """
        Compute staged reward for pick-and-place task.

        Args:
            env_state: Dictionary containing:
                - gripper_pos: np.array of gripper position
                - gripper_closed: bool indicating if gripper is closed
                - object_pos: np.array of object position
                - object_grasped: bool indicating if object is grasped
                - goal_pos: np.array of goal bin position
                - table_height: float of table surface height

        Returns:
            Tuple of (total_reward, info_dict)
        """
        gripper_pos = env_state["gripper_pos"]
        object_pos = env_state["object_pos"]
        goal_pos = env_state["goal_pos"]
        object_grasped = env_state.get("object_grasped", False)
        table_height = env_state.get("table_height", 0.9)

        reward = 0.0
        info = {
            "stage": "reach",
            "reach_dist": 0.0,
            "lift_height": 0.0,
            "approach_dist": 0.0,
            "success": False,
        }

        # Stage 1: Reach - reward for reducing distance to object
        gripper_to_object = np.linalg.norm(gripper_pos - object_pos)
        info["reach_dist"] = gripper_to_object

        reach_reward = max(0, 1.0 - gripper_to_object / 0.5)  # Normalize by max expected distance
        reward += self.weights["reach"] * reach_reward

        if gripper_to_object > self.reach_threshold and not object_grasped:
            info["stage"] = "reach"
            return reward * self.max_reward, info

        # Stage 2: Grasp - binary reward for grasping
        if object_grasped:
            reward += self.weights["grasp"]
            self.stages_completed.add("grasp")
        else:
            info["stage"] = "grasp"
            return reward * self.max_reward, info

        # Stage 3: Lift - reward for lifting object
        lift_amount = object_pos[2] - table_height
        info["lift_height"] = lift_amount

        if lift_amount > 0:
            lift_reward = min(1.0, lift_amount / self.lift_height)
            reward += self.weights["lift"] * lift_reward

        if lift_amount < self.lift_height * 0.5:
            info["stage"] = "lift"
            return reward * self.max_reward, info

        # Stage 4: Approach - reward for moving toward goal
        object_to_goal = np.linalg.norm(object_pos[:2] - goal_pos[:2])
        info["approach_dist"] = object_to_goal

        approach_reward = max(0, 1.0 - object_to_goal / 0.5)  # Normalize
        reward += self.weights["approach"] * approach_reward

        if object_to_goal > self.approach_threshold:
            info["stage"] = "approach"
            return reward * self.max_reward, info

        # Stage 5: Lower - reward for lowering object into bin
        height_above_goal = object_pos[2] - goal_pos[2]
        lower_reward = max(0, 1.0 - height_above_goal / self.lift_height)
        reward += self.weights["lower"] * lower_reward

        if height_above_goal > 0.02:
            info["stage"] = "lower"
            return reward * self.max_reward, info

        # Stage 6: Success - object in bin
        if object_to_goal < self.approach_threshold and height_above_goal < 0.02:
            reward += self.weights["success"]
            info["success"] = True
            info["stage"] = "success"

        return reward * self.max_reward, info


class PushReward(StagedReward):
    """
    Staged rewards for push objective.
    No lift stage - object must be pushed along the surface.
    """

    def __init__(
        self,
        reach_threshold: float = 0.02,
        max_lift_height: float = 0.03,  # Episode ends if lifted too high
        approach_threshold: float = 0.05,
        max_reward: float = 1.0,
    ):
        super().__init__(max_reward)
        self.reach_threshold = reach_threshold
        self.max_lift_height = max_lift_height
        self.approach_threshold = approach_threshold

        self.weights = {
            "reach": 0.15,
            "grasp": 0.15,
            "approach": 0.45,
            "success": 0.25,
        }

    def compute_reward(self, env_state: Dict) -> Tuple[float, Dict]:
        """Compute staged reward for push task."""
        gripper_pos = env_state["gripper_pos"]
        object_pos = env_state["object_pos"]
        goal_pos = env_state["goal_pos"]
        object_grasped = env_state.get("object_grasped", False)
        table_height = env_state.get("table_height", 0.9)

        reward = 0.0
        info = {"stage": "reach", "success": False, "terminated": False}

        # Check for illegal lift
        if object_pos[2] - table_height > self.max_lift_height:
            info["terminated"] = True
            info["stage"] = "illegal_lift"
            return 0.0, info

        # Stage 1: Reach
        gripper_to_object = np.linalg.norm(gripper_pos - object_pos)
        reach_reward = max(0, 1.0 - gripper_to_object / 0.5)
        reward += self.weights["reach"] * reach_reward

        if gripper_to_object > self.reach_threshold and not object_grasped:
            info["stage"] = "reach"
            return reward * self.max_reward, info

        # Stage 2: Grasp
        if object_grasped:
            reward += self.weights["grasp"]
        else:
            info["stage"] = "grasp"
            return reward * self.max_reward, info

        # Stage 3: Approach (push toward goal)
        object_to_goal = np.linalg.norm(object_pos[:2] - goal_pos[:2])
        approach_reward = max(0, 1.0 - object_to_goal / 0.5)
        reward += self.weights["approach"] * approach_reward

        if object_to_goal > self.approach_threshold:
            info["stage"] = "approach"
            return reward * self.max_reward, info

        # Stage 4: Success
        reward += self.weights["success"]
        info["success"] = True
        info["stage"] = "success"

        return reward * self.max_reward, info


class TrashCanReward(StagedReward):
    """
    Staged rewards for trash_can objective.

    Similar to pick_and_place, but the object must be dropped into a trash can.

    Stages:
    1. Reach: Reward for reducing gripper-to-object distance
    2. Grasp: Binary reward for grasping the object
    3. Lift: Reward for lifting the object above trash can opening
    4. Approach: Reward for moving object toward the trash can
    5. Drop: Reward for dropping object into the trash can
    6. Success: Binary reward for task completion
    """

    def __init__(
        self,
        reach_threshold: float = 0.02,
        lift_height: float = 0.15,  # Must lift above trash can opening
        approach_threshold: float = 0.08,  # Trash can radius
        max_reward: float = 1.0,
    ):
        super().__init__(max_reward)
        self.reach_threshold = reach_threshold
        self.lift_height = lift_height
        self.approach_threshold = approach_threshold

        # Reward weights for each stage
        self.weights = {
            "reach": 0.1,
            "grasp": 0.1,
            "lift": 0.2,
            "approach": 0.2,
            "drop": 0.15,
            "success": 0.25,
        }

    def compute_reward(self, env_state: Dict) -> Tuple[float, Dict]:
        """Compute staged reward for trash_can task."""
        gripper_pos = env_state["gripper_pos"]
        object_pos = env_state["object_pos"]
        goal_pos = env_state["goal_pos"]  # Trash can position
        object_grasped = env_state.get("object_grasped", False)
        table_height = env_state.get("table_height", 0.9)

        reward = 0.0
        info = {
            "stage": "reach",
            "reach_dist": 0.0,
            "lift_height": 0.0,
            "approach_dist": 0.0,
            "success": False,
        }

        # Stage 1: Reach
        gripper_to_object = np.linalg.norm(gripper_pos - object_pos)
        info["reach_dist"] = gripper_to_object

        reach_reward = max(0, 1.0 - gripper_to_object / 0.5)
        reward += self.weights["reach"] * reach_reward

        if gripper_to_object > self.reach_threshold and not object_grasped:
            info["stage"] = "reach"
            return reward * self.max_reward, info

        # Stage 2: Grasp
        if object_grasped:
            reward += self.weights["grasp"]
            self.stages_completed.add("grasp")
        else:
            info["stage"] = "grasp"
            return reward * self.max_reward, info

        # Stage 3: Lift - must lift above trash can opening
        lift_amount = object_pos[2] - table_height
        info["lift_height"] = lift_amount

        if lift_amount > 0:
            lift_reward = min(1.0, lift_amount / self.lift_height)
            reward += self.weights["lift"] * lift_reward

        if lift_amount < self.lift_height * 0.5:
            info["stage"] = "lift"
            return reward * self.max_reward, info

        # Stage 4: Approach - move object over trash can
        object_to_goal_xy = np.linalg.norm(object_pos[:2] - goal_pos[:2])
        info["approach_dist"] = object_to_goal_xy

        approach_reward = max(0, 1.0 - object_to_goal_xy / 0.5)
        reward += self.weights["approach"] * approach_reward

        if object_to_goal_xy > self.approach_threshold:
            info["stage"] = "approach"
            return reward * self.max_reward, info

        # Stage 5: Drop - release object into trash can
        # Object should be inside trash can horizontally and descending
        if not object_grasped and object_to_goal_xy < self.approach_threshold:
            # Object has been released over trash can
            drop_reward = 1.0
            reward += self.weights["drop"] * drop_reward
            self.stages_completed.add("drop")

            # Check if object has fallen into trash can (below opening height)
            if object_pos[2] < table_height + 0.15:  # Below trash can rim
                reward += self.weights["success"]
                info["success"] = True
                info["stage"] = "success"
            else:
                info["stage"] = "drop"
        else:
            info["stage"] = "drop"

        return reward * self.max_reward, info


class ShelfReward(StagedReward):
    """
    Staged rewards for shelf objective.

    The object must be placed on an elevated shelf platform.

    Stages:
    1. Reach: Reward for reducing gripper-to-object distance
    2. Grasp: Binary reward for grasping the object
    3. Lift: Reward for lifting the object to shelf height
    4. Align: Reward for aligning object with shelf position
    5. Approach: Reward for moving object onto shelf surface
    6. Success: Binary reward for task completion (object stable on shelf)
    """

    def __init__(
        self,
        reach_threshold: float = 0.02,
        shelf_height: float = 0.16,  # Height of shelf surface
        align_threshold: float = 0.05,
        max_reward: float = 1.0,
    ):
        super().__init__(max_reward)
        self.reach_threshold = reach_threshold
        self.shelf_height = shelf_height
        self.align_threshold = align_threshold

        # Reward weights for each stage
        self.weights = {
            "reach": 0.1,
            "grasp": 0.1,
            "lift": 0.2,
            "align": 0.2,
            "approach": 0.15,
            "success": 0.25,
        }

    def compute_reward(self, env_state: Dict) -> Tuple[float, Dict]:
        """Compute staged reward for shelf task."""
        gripper_pos = env_state["gripper_pos"]
        object_pos = env_state["object_pos"]
        goal_pos = env_state["goal_pos"]  # Shelf position
        object_grasped = env_state.get("object_grasped", False)
        table_height = env_state.get("table_height", 0.9)

        reward = 0.0
        info = {
            "stage": "reach",
            "reach_dist": 0.0,
            "lift_height": 0.0,
            "align_dist": 0.0,
            "success": False,
        }

        # Stage 1: Reach
        gripper_to_object = np.linalg.norm(gripper_pos - object_pos)
        info["reach_dist"] = gripper_to_object

        reach_reward = max(0, 1.0 - gripper_to_object / 0.5)
        reward += self.weights["reach"] * reach_reward

        if gripper_to_object > self.reach_threshold and not object_grasped:
            info["stage"] = "reach"
            return reward * self.max_reward, info

        # Stage 2: Grasp
        if object_grasped:
            reward += self.weights["grasp"]
            self.stages_completed.add("grasp")
        else:
            info["stage"] = "grasp"
            return reward * self.max_reward, info

        # Stage 3: Lift - lift to shelf height
        target_height = table_height + self.shelf_height
        lift_amount = object_pos[2] - table_height
        info["lift_height"] = lift_amount

        if lift_amount > 0:
            lift_reward = min(1.0, lift_amount / self.shelf_height)
            reward += self.weights["lift"] * lift_reward

        if lift_amount < self.shelf_height * 0.5:
            info["stage"] = "lift"
            return reward * self.max_reward, info

        # Stage 4: Align - align horizontally with shelf
        object_to_shelf_xy = np.linalg.norm(object_pos[:2] - goal_pos[:2])
        info["align_dist"] = object_to_shelf_xy

        align_reward = max(0, 1.0 - object_to_shelf_xy / 0.5)
        reward += self.weights["align"] * align_reward

        if object_to_shelf_xy > self.align_threshold:
            info["stage"] = "align"
            return reward * self.max_reward, info

        # Stage 5: Approach - place on shelf surface
        height_diff = abs(object_pos[2] - target_height)
        approach_reward = max(0, 1.0 - height_diff / 0.1)
        reward += self.weights["approach"] * approach_reward

        if height_diff > 0.03:
            info["stage"] = "approach"
            return reward * self.max_reward, info

        # Stage 6: Success - object on shelf
        if object_to_shelf_xy < self.align_threshold and height_diff < 0.03:
            reward += self.weights["success"]
            info["success"] = True
            info["stage"] = "success"

        return reward * self.max_reward, info


def get_reward_function(objective: str) -> StagedReward:
    """Factory function to get the appropriate reward function for an objective."""
    reward_classes = {
        "pick_and_place": PickAndPlaceReward,
        "push": PushReward,
        "trash_can": TrashCanReward,
        "shelf": ShelfReward,
    }

    if objective not in reward_classes:
        raise ValueError(f"Unknown objective: {objective}. Available: {list(reward_classes.keys())}")

    return reward_classes[objective]()
