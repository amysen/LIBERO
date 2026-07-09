"""
CompoSuite objects for compositional RL tasks.

Objects are designed with distinct grasp orientations:
- Box: can be picked up from the top
- HollowBox: must be gripped by edges
- Dumbbell: must be grasped horizontally by the bar
- Plate: must be grasped horizontally by the edge
"""

import os
import numpy as np
from robosuite.models.objects import MujocoXMLObject
from libero.libero.envs.base_object import register_object

import pathlib

ASSETS_PATH = pathlib.Path(__file__).parent.parent.parent.absolute()


def _xml_with_optional_color(base_name: str, color: str = None) -> str:
    return f"{base_name}_{color}" if color else base_name


class CompoSuiteBaseObject(MujocoXMLObject):
    """Base class for CompoSuite graspable objects."""

    def __init__(self, name, xml_name, grasp_orientation="top"):
        super().__init__(
            os.path.join(
                str(ASSETS_PATH),
                f"assets/composuite_objects/{xml_name}.xml",
            ),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "composuite_" + xml_name.replace("composuite_", "")
        self.grasp_orientation = grasp_orientation
        self.rotation = (0.0, 0.0)
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


@register_object
class CompoSuiteBox(CompoSuiteBaseObject):
    """
    A simple cuboid that can be picked up from the top.
    This is the easiest object to grasp in CompoSuite.
    """

    def __init__(self, name="composuite_box", color=None):
        super().__init__(
            name=name,
            xml_name=_xml_with_optional_color("composuite_box", color),
            grasp_orientation="top",
        )


@register_object
class CompoSuiteHollowBox(CompoSuiteBaseObject):
    """
    An open package/box that must be gripped by its edges.

    The hollow box is larger than the gripper opening, so the gripper
    cannot grasp it from both sides like a solid box. Instead, the
    agent must learn to grip one of its edges.
    """

    def __init__(self, name="composuite_hollow_box", color=None):
        super().__init__(
            name=name,
            xml_name=_xml_with_optional_color("composuite_hollow_box", color),
            grasp_orientation="edge",
        )


@register_object
class CompoSuitePlate(CompoSuiteBaseObject):
    """
    A flat circular plate that must be grasped horizontally by the edge.

    The plate's diameter is larger than the gripper opening, so the
    agent must approach from the side and grasp the edge horizontally.
    """

    # Disc half-heights per curriculum stage (must match the XMLs).
    THICKNESS_HALF_HEIGHT = {"thin": 0.009, "thick": 0.018}

    def __init__(self, name="composuite_plate", color=None, thickness="thin"):
        assert thickness in self.THICKNESS_HALF_HEIGHT, (
            f"Unknown plate thickness: {thickness}. "
            f"Available: {list(self.THICKNESS_HALF_HEIGHT)}"
        )
        base = "composuite_plate" if thickness == "thin" else "composuite_plate_thick"
        super().__init__(
            name=name,
            xml_name=_xml_with_optional_color(base, color),
            grasp_orientation="horizontal_edge",
        )
        self.thickness = thickness
        # Read by the scripted collector to set grasp/drop heights.
        self.disc_half_height = self.THICKNESS_HALF_HEIGHT[thickness]


@register_object
class CompoSuiteDumbbell(CompoSuiteBaseObject):
    """
    A dumbbell placed upright with weights larger than the gripper.

    The weights at both ends are larger than the gripper opening,
    so the agent must grasp the bar horizontally in the middle.
    """

    def __init__(self, name="composuite_dumbbell", color=None):
        super().__init__(
            name=name,
            xml_name=_xml_with_optional_color("composuite_dumbbell", color),
            grasp_orientation="horizontal_bar",
        )


# =============================================================================
# OBSTACLES - Static obstacles that modify task difficulty
# =============================================================================


class CompoSuiteObstacle(MujocoXMLObject):
    """Base class for CompoSuite static obstacles."""

    def __init__(self, name, xml_name):
        super().__init__(
            os.path.join(
                str(ASSETS_PATH),
                f"assets/composuite_objects/{xml_name}.xml",
            ),
            name=name,
            joints=None,  # Static obstacle, no joints
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "obstacle"


class ObjectWall(CompoSuiteObstacle):
    """
    A wall placed between the robot and the object area.

    Forces the robot to reach around or over the wall to grasp the object.
    """

    def __init__(self, name="object_wall"):
        super().__init__(name=name, xml_name="composuite_object_wall")


class ObjectDoor(CompoSuiteObstacle):
    """
    A doorway/opening that the robot arm must navigate through.

    The robot must thread its arm through the opening to reach the object,
    adding constraints on the approach trajectory.
    """

    def __init__(self, name="object_door"):
        super().__init__(name=name, xml_name="composuite_object_door")


class PlateShelf(CompoSuiteObstacle):
    """
    A small wooden shelf-edge fixture that the plate disc rests on.

    Static (no joints): when the robot pulls the plate horizontally off
    the shelf, the disc separates physically while the shelf stays put.
    """

    def __init__(self, name="plate_shelf"):
        super().__init__(name=name, xml_name="composuite_plate_shelf")


class GoalWall(CompoSuiteObstacle):
    """
    A wall placed between the left bin (object) and right bin (goal).

    Forces the robot to lift the object over the wall during pick-and-place,
    preventing direct horizontal transfer.
    """

    def __init__(self, name="goal_wall"):
        super().__init__(name=name, xml_name="composuite_goal_wall")


def get_obstacle(obstacle_type: str, name: str = None):
    """Factory function to create CompoSuite obstacles."""
    if obstacle_type == "none":
        return None

    obstacle_classes = {
        "object_wall": ObjectWall,
        "object_door": ObjectDoor,
        "goal_wall": GoalWall,
    }

    if obstacle_type not in obstacle_classes:
        raise ValueError(f"Unknown obstacle type: {obstacle_type}. Available: {list(obstacle_classes.keys())}")

    if name is None:
        name = obstacle_type

    return obstacle_classes[obstacle_type](name=name)


# =============================================================================
# GOAL OBJECTS - Goal locations for different objectives
# =============================================================================


class TrashCan(CompoSuiteObstacle):
    """
    A trash can (cylindrical container) for trash_can objective.

    The robot must drop the object into the trash can opening.
    """

    def __init__(self, name="trash_can"):
        super().__init__(name=name, xml_name="composuite_trash_can")


class Shelf(CompoSuiteObstacle):
    """
    A shelf (elevated platform) for shelf objective.

    The robot must place the object on top of the shelf surface.
    """

    def __init__(self, name="shelf"):
        super().__init__(name=name, xml_name="composuite_shelf")


class TargetBinObject(CompoSuiteObstacle):
    """
    A shallow open-top tray used as the visual + physical goal region for the
    pick_and_place objective. Without it the goal location is invisible to the
    policy, which makes zero-shot VLA placement essentially impossible.
    """

    def __init__(self, name="target_bin"):
        super().__init__(name=name, xml_name="composuite_target_bin")


def get_goal_object(objective_type: str, name: str = None):
    """Factory function to create goal objects for different objectives."""
    if objective_type == "push":
        return None  # Push slides on the table; a raised tray would block it.

    goal_classes = {
        "pick_and_place": TargetBinObject,
        "trash_can": TrashCan,
        "shelf": Shelf,
    }

    if objective_type not in goal_classes:
        raise ValueError(f"Unknown objective type: {objective_type}. Available: {list(goal_classes.keys())}")

    if name is None:
        name = objective_type

    return goal_classes[objective_type](name=name)


# =============================================================================
# CLUTTER - Movable distractor objects (5th compositional axis)
# =============================================================================
#
# Clutter modes (set via the `clutter` axis on CompoSuiteEnv):
#   - "none":          no distractors (baseline).
#   - "all_objects":   the other CompoSuite graspable objects are spawned as
#                       movable decoys alongside the target. Forces the policy
#                       to identify the correct object by shape.
#   - "decoys":        three colored variants (red, blue, green) of the
#                       CURRENT target object are added. Same shape, different
#                       color — forces visual color discrimination so the
#                       policy must pick the original (uncolored) target
#                       rather than a same-shape decoy.
#   - "random":        a few random LIBERO assets (HOPE pantry items) are
#                       added as miscellaneous distractor clutter.
#
# All clutter is loaded with free joints so the gripper can bump or pick it.
# Initial positions are sampled on unused regions of the table so clutter does
# not start in the spawn / goal / obstacle layout of the underlying task.


class MovableDecoy(MujocoXMLObject):
    """Generic movable decoy loaded from an arbitrary asset XML path.

    Free-jointed so it can be displaced by the gripper, while still being
    placed manually by CompoSuiteEnv's clutter sampler at reset time.
    """

    def __init__(self, name: str, xml_abs_path: str):
        super().__init__(
            xml_abs_path,
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "clutter"


# Names available on the clutter axis. Mirrors OBSTACLES / OBJECTIVES style.
CLUTTER = ["none", "all_objects", "decoys", "random"]


# Colors used for the "decoys" mode. Each color must have a corresponding
# composuite_<object>_<color>.xml asset for every entry in OBJECTS that the
# clutter axis is exercised against.
PRIMARY_COLORS = {
    "red": (0.85, 0.10, 0.10, 1.0),
    "blue": (0.10, 0.30, 0.85, 1.0),
    "green": (0.10, 0.65, 0.20, 1.0),
}

_DECOY_COLORS = list(PRIMARY_COLORS)


# Asset paths for the random-clutter pool (HOPE pantry items).
_RANDOM_CLUTTER_ASSETS = [
    ("alphabet_soup", "stable_hope_objects/alphabet_soup/alphabet_soup.xml"),
    ("ketchup",       "stable_hope_objects/ketchup/ketchup.xml"),
    ("butter",        "stable_hope_objects/butter/butter.xml"),
    ("cookies",       "stable_hope_objects/cookies/cookies.xml"),
]


def _composuite_xml(name: str) -> str:
    return os.path.join(str(ASSETS_PATH), "assets/composuite_objects", f"{name}.xml")


def _asset_xml(rel_path: str) -> str:
    return os.path.join(str(ASSETS_PATH), "assets", rel_path)


def get_clutter_objects(
    clutter_type: str, target_object_type: str, target_color: str = None
):
    """Factory: return a list of (MovableDecoy, slot_index) for the clutter mode.

    The slot_index is an integer 0..N referring to one of the predefined
    clutter slots laid out in CompoSuiteEnv._get_clutter_slot_positions().
    Returning the slot index here keeps placement logic centralized in the
    env while letting the factory choose how many decoys to spawn.

    Args:
        clutter_type: one of CLUTTER.
        target_object_type: the env's `object_type` (so "all_objects" can
            exclude the target from the decoy set).
        target_color: optional primary target color to exclude from same-shape
            decoys.

    Returns:
        List of tuples [(MovableDecoy, slot_idx), ...].
    """
    if clutter_type == "none":
        return []

    if clutter_type not in CLUTTER:
        raise ValueError(
            f"Unknown clutter type: {clutter_type}. Available: {CLUTTER}"
        )

    decoys = []

    if clutter_type == "all_objects":
        # Spawn box / dumbbell / plate as movable decoys, excluding the target.
        candidates = ["box", "dumbbell", "plate"]
        candidates = [c for c in candidates if c != target_object_type]
        for slot_idx, obj in enumerate(candidates):
            decoys.append((
                MovableDecoy(
                    name=f"clutter_{obj}",
                    xml_abs_path=_composuite_xml(f"composuite_{obj}"),
                ),
                slot_idx,
            ))

    elif clutter_type == "decoys":
        # Three colored variants of the CURRENT target object's shape.
        # Same silhouette as the target, distinct color → policy must use
        # color (or position) to pick the original target.
        decoy_colors = [color for color in _DECOY_COLORS if color != target_color]
        for slot_idx, color in enumerate(decoy_colors):
            decoy_asset = f"composuite_{target_object_type}_{color}"
            decoys.append((
                MovableDecoy(
                    name=f"clutter_{target_object_type}_{color}",
                    xml_abs_path=_composuite_xml(decoy_asset),
                ),
                slot_idx,
            ))

    elif clutter_type == "random":
        # Pull a few HOPE pantry items as miscellaneous clutter.
        for slot_idx, (label, rel_path) in enumerate(_RANDOM_CLUTTER_ASSETS[:3]):
            decoys.append((
                MovableDecoy(
                    name=f"clutter_{label}",
                    xml_abs_path=_asset_xml(rel_path),
                ),
                slot_idx,
            ))

    return decoys


# Target bin for pick-and-place tasks
class TargetBin:
    """Represents a target bin region for pick-and-place objectives."""

    def __init__(self, name, pos, size=(0.1, 0.1, 0.02)):
        self.name = name
        self.pos = np.array(pos)
        self.size = np.array(size)

    def contains(self, object_pos):
        """Check if an object position is within the bin."""
        diff = np.abs(object_pos[:2] - self.pos[:2])
        return np.all(diff < self.size[:2])
