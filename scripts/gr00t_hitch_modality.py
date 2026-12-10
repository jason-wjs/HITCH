"""Isaac-GR00T modality configuration for HITCH Unitree G1 (79-D ego proprio + 49-D ego-ref action)."""

from __future__ import annotations

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

HITCH_STATE_SLICES = [
    ("imu_gravity", 0, 3),
    ("pelvis_z", 3, 4),
    ("imu_gyro", 4, 7),
    ("body_q", 7, 36),
    ("body_dq", 36, 65),
    ("hand_q", 65, 79),
]

HITCH_ACTION_SLICES = [
    ("base_dxy", 0, 2),
    ("base_dyaw", 2, 3),
    ("base_z", 3, 4),
    ("base_rp", 4, 6),
    ("body_q", 6, 35),
    ("hand_cmd", 35, 49),
]
HITCH_ACTION_KEYS = [k for k, _, _ in HITCH_ACTION_SLICES]
HITCH_ACTION_HORIZON = 40
HITCH_LANGUAGE_KEY = "annotation.human.task_description"

HITCH_G1_MODALITY_CONFIG = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["ego"],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[k for k, _, _ in HITCH_STATE_SLICES],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(HITCH_ACTION_HORIZON)),
        modality_keys=HITCH_ACTION_KEYS,
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            )
            for _ in HITCH_ACTION_KEYS
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=[HITCH_LANGUAGE_KEY],
    ),
}

register_modality_config(HITCH_G1_MODALITY_CONFIG, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
