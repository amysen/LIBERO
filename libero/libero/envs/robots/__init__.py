from .mounted_panda import MountedPanda
from .on_the_ground_panda import OnTheGroundPanda

from robosuite.robots.single_arm import SingleArm
from robosuite.robots import ROBOT_CLASS_MAPPING

ROBOT_CLASS_MAPPING.update(
    {
        "MountedPanda": SingleArm,
        "OnTheGroundPanda": SingleArm,
    }
)

# CompoSuite robots
try:
    from libero.libero.envs.composuite.robots import MountedIIWA, MountedJaco, MountedGen3
    ROBOT_CLASS_MAPPING.update(
        {
            "MountedIIWA": SingleArm,
            "MountedJaco": SingleArm,
            "MountedGen3": SingleArm,
        }
    )
except ImportError:
    pass  # CompoSuite not installed
