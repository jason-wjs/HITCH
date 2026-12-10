"""Body-only palm reachability map per G1 hand configuration (for visual-only CAP stance/posture selection).

Depends solely on the robot's kinematic model (zero scene or privileged object info). Given a measured target
position in observation frame O, ``choose_posture`` recommends a feasible pelvis height, torso pitch, and
standoff xy so the palm can reach the target cleanly without hitting IK/reachability refusals.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from wbc.core.layout import ROOT_QUAT, WAIST
from wbc.core.request import Orientation
from wbc.helpers.arm_ik import ArmIK
from wbc.helpers.gait import balance_pose
from wbc.robot.hands import HANDS, Hand, current_hand
from wbc.robot.model import nominal_pose

DEFAULT_HEIGHTS = (0.75, 0.65, 0.55, 0.45)
DEFAULT_PITCHES = (0, 10, 20, 25)


def compute_reachability(
    hand: Hand | None = None,
    heights: tuple[float, ...] = DEFAULT_HEIGHTS,
    pitches: tuple[int, ...] = DEFAULT_PITCHES,
) -> dict:
    """Compute a compact body-only reachability table for ``hand`` using HITCH's own balance pose + ArmIK."""
    hand = hand or current_hand()
    solvers = {side: ArmIK(side) for side in ("left", "right")}
    xs = np.linspace(0.24, 0.50, 6)
    ys_left = np.linspace(0.06, 0.30, 5)
    zs = np.linspace(0.45, 1.15, 8)
    entries = []
    for h in heights:
        for pitch in pitches:
            pelvis_pitch, waist_pitch = balance_pose(h)
            base = nominal_pose(h).copy()
            base[ROOT_QUAT] = Rotation.from_euler("y", pelvis_pitch).as_quat(scalar_first=True)
            base[WAIST] = np.array([0.0, 0.0, waist_pitch + np.radians(pitch)])
            for side in ("left", "right"):
                sign = 1.0 if side == "left" else -1.0
                solver = solvers[side]
                ori = Orientation(palm="inward").matrix(side)
                good = []
                for x in xs:
                    for y in sign * ys_left:
                        for z in zs:
                            # ArmIK expects target in pelvis-heading frame relative to pelvis xyz
                            rel = np.array([x, y, z - base[2]], float)
                            res = solver.solve(base, rel, ori, solver.nominal)
                            if res.feasible:
                                good.append((x, y, z))
                if not good:
                    continue
                pts = np.asarray(good)
                entries.append(
                    {
                        "height": float(h),
                        "pitch_deg": int(pitch),
                        "side": side,
                        "x_range": [round(float(pts[:, 0].min()), 3), round(float(pts[:, 0].max()), 3)],
                        "y_range": [round(float(pts[:, 1].min()), 3), round(float(pts[:, 1].max()), 3)],
                        "z_range": [round(float(pts[:, 2].min()), 3), round(float(pts[:, 2].max()), 3)],
                        "center_xyz": [round(float(v), 3) for v in pts.mean(axis=0)],
                        "samples": int(len(pts)),
                    }
                )
    return {"hand": hand.name, "palm": list(hand.palm), "entries": entries}


@lru_cache(maxsize=8)
def reachability_map(hand_name: str | None = None, cache_dir: Path | None = None) -> dict:
    """Return cached reachability table for ``hand_name`` (reads JSON cache if present)."""
    hand = HANDS[hand_name] if hand_name else current_hand()
    if cache_dir is not None:
        path = Path(cache_dir) / f"reachability_{hand.name}.json"
        if path.is_file():
            return json.loads(path.read_text())
        table = compute_reachability(hand)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table, indent=2) + "\n")
        return table
    return compute_reachability(hand)


def choose_posture(
    target_xyz: tuple[float, float, float] | np.ndarray,
    *,
    side: str = "right",
    table: dict | None = None,
    hand_name: str | None = None,
) -> dict:
    """Pick the most upright (highest pelvis, smallest pitch) posture and standoff walk target for ``target_xyz``."""
    table = table or reachability_map(hand_name)
    tx, ty, tz = map(float, target_xyz)
    candidates = [e for e in table["entries"] if e["side"] == side]
    if not candidates:
        raise ValueError(f"no reachability entries for side={side!r}")

    def score(e):
        zlo, zhi = e["z_range"]
        z_miss = max(0.0, zlo - tz, tz - zhi)
        return (round(z_miss, 3), -e["height"], e["pitch_deg"])

    best = min(candidates, key=score)
    cx, cy, _ = best["center_xyz"]
    return {
        "height": best["height"],
        "pitch_deg": best["pitch_deg"],
        "walk_target": [round(tx - cx, 3), round(ty - cy, 3)],
        "expected_local_xyz": [round(cx, 3), round(cy, 3), round(tz, 3)],
        "entry": best,
    }
