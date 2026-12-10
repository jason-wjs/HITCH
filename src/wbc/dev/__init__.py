"""Robot-Dev data generation package (split-ready modular core).

Contains:
- ``oracle``: Read-only semi-privileged MuJoCo/LocoManiLab scene geometry & visibility oracle (P1).
- ``primitives``: 6 reusable whole-body primitives with mandatory look-before-act & arc-length retiming.
- ``storyboard``: Zero-teleop Storyboard extractor & failure diagnostic formatter.
- ``engine``: Robot-Dev Teacher synthesis/refinement loop & view-aware pose/spawn expander.
"""

from wbc.dev.oracle import SceneOracle
from wbc.dev.primitives import SemiPrivilegedEnv, retime_waypoints
from wbc.dev.storyboard import Storyboard, extract_storyboard_from_episode, storyboard_from_task_spec

__all__ = [
    "SceneOracle",
    "SemiPrivilegedEnv",
    "Storyboard",
    "extract_storyboard_from_episode",
    "retime_waypoints",
    "storyboard_from_task_spec",
]
