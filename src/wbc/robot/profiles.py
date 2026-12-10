"""Declarative hardware embodiment profiles for Unitree G1 configurations.

Select a profile with ``--profile NAME`` or ``WBC_PROFILE=NAME`` to bind matching hand, camera, and
safety settings consistently across simulation, planning, evaluation, and data export. Explicit
``WBC_HAND`` / ``--camera`` overrides remain supported for backward compatibility.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class EmbodimentProfile:
    name: str
    hand: str
    camera: str
    fixed_camera: bool
    hand_primitives: tuple[str, ...]
    description: str

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "hand": self.hand,
            "camera": self.camera,
            "fixed_camera": self.fixed_camera,
            "hand_primitives": list(self.hand_primitives),
            "description": self.description,
        }


PROFILES: dict[str, EmbodimentProfile] = {
    "g1_rubber_d455": EmbodimentProfile(
        name="g1_rubber_d455",
        hand="rubber",
        camera="d455",
        fixed_camera=False,
        hand_primitives=(),
        description="HITCH stock G1 with fixed rubber hands and two-axis servo D455 head.",
    ),
    "g1_dex3_d455": EmbodimentProfile(
        name="g1_dex3_d455",
        hand="dex3",
        camera="d455",
        fixed_camera=False,
        hand_primitives=("open", "closed"),
        description="Unitree G1 with Dex3-1 hands and two-axis servo D455 head.",
    ),
    "g1_stock_d435_forearm": EmbodimentProfile(
        name="g1_stock_d435_forearm",
        hand="forearm",
        camera="d435",
        fixed_camera=True,
        hand_primitives=(),
        description="Stock Unitree G1 with bare wrists and built-in fixed D435 camera.",
    ),
    "g1_revo2_zedmini": EmbodimentProfile(
        name="g1_revo2_zedmini",
        hand="revo2",
        camera="zed_mini",
        fixed_camera=True,
        hand_primitives=("open", "closed", "power", "pinch", "lateral"),
        description="Lab G1 with BrainCo Revo2 dexterous hands and ZED Mini in custom head shell (G1上盖.step).",
    ),
}


def get_profile(name: str) -> EmbodimentProfile:
    if name not in PROFILES:
        raise ValueError(f"unknown embodiment profile {name!r}; known profiles: {sorted(PROFILES)}")
    return PROFILES[name]


def current_profile(name: str | None = None) -> EmbodimentProfile | None:
    selected = name or os.environ.get("WBC_PROFILE")
    return get_profile(selected) if selected else None


def apply_profile_env(env: dict[str, str], profile: EmbodimentProfile) -> dict[str, str]:
    out = dict(env)
    out["WBC_PROFILE"] = profile.name
    out["WBC_HAND"] = profile.hand
    return out
