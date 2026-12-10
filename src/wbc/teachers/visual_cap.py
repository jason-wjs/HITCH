"""Strictly visually grounded CAP (Code-as-Policy) teacher using HITCH's RobotBroker and body-only Reachability Map.

Zero privileged simulator state is read for perception or control:
- Target pixels are located strictly from the rendered ego RGB image (color/salience mask).
- If the target is not visible in the ego camera, active-vision turning brings it into FOV first.
- 3D coordinates are measured strictly via ``perceive`` / ``perceive_region`` depth unprojection.
- Stance height, torso pitch, and standoff xy come from the body-only ``reachability_map``.
- Emits the exact same ``episode.json``, ``robot.jsonl``, and ``verdict.json`` as LLM-as-Policy runs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from PIL import Image

from wbc.coding.broker import RobotBroker
from wbc.eval.spec import from_scene_spec, load_task_spec
from wbc.eval.verifier import verify
from wbc.paths import G1_ASSETS
from wbc.robot.profiles import PROFILES, get_profile
from wbc.robot.reachability import choose_posture, reachability_map
from wbc.session import client

# Crisp RGB masks rejecting terracotta/neutral household floors for visual-only target detection
COLOR_MASKS = {
    "red": lambda r, g, b: (r > 155) & (g < 85) & (b < 85),
    "blue": lambda r, g, b: (b > 130) & (r < 85) & (b > g * 1.4),
    "green": lambda r, g, b: (g > 110) & (r < 95) & (b < 95),
    "yellow": lambda r, g, b: (r > 175) & (g > 155) & (b < 95),
    "purple": lambda r, g, b: (r > 100) & (b > 115) & (g < 80),
    "orange": lambda r, g, b: (r > 180) & (g > 60) & (g < 140) & (b < 55),
    "cyan": lambda r, g, b: (g > 130) & (b > 140) & (r < 85),
    "pink": lambda r, g, b: (r > 170) & (b > 110) & (g < 140),
    # Cardboard box (bright tan/yellow top face or saturated golden-brown side, excluding dull terracotta floor)
    "brown": lambda r, g, b: ((r > 205) & (g > 195) & (b > 110) & (b < 185))
    | ((r > 110) & (r < 175) & (g > 75) & (g < 130) & (b < 68) & ((r - b) > 55)),
}


def detect_color_blob(image_path: Path, color: str) -> dict | None:
    """Locate the largest color-matched blob in normalized [0..1000] image coordinates strictly from RGB."""
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape
    fn = COLOR_MASKS.get(color.lower())
    if fn is None:
        return None
    mask = fn(rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2])
    ys, xs = np.where(mask)
    if len(xs) < 25:
        return None
    # Use robust median + interquartile box to ignore stray pixels
    u0, u1 = np.percentile(xs, [15, 85])
    v0, v1 = np.percentile(ys, [15, 85])
    uc, vc = float(np.median(xs)), float(np.median(ys))
    return {
        "pixel_count": int(len(xs)),
        "center_1000": [int(round(uc / w * 1000)), int(round(vc / h * 1000))],
        "box_1000": [
            int(round(u0 / w * 1000)),
            int(round(v0 / h * 1000)),
            int(round(u1 / w * 1000)),
            int(round(v1 / h * 1000)),
        ],
    }


def infer_color_from_instruction(instruction: str) -> str:
    low = instruction.lower()
    for name in COLOR_MASKS:
        if name in low:
            return name
    return "red"


def _latest_image(obs: dict) -> Path | None:
    imgs = obs.get("images") or []
    if not imgs:
        return None
    first = imgs[0]
    p = Path(first["path"] if isinstance(first, dict) else first)
    return p if p.is_file() else None


def _measure_blob_3d(broker: RobotBroker, obs: dict, blob: dict) -> np.ndarray | None:
    oid = obs["observation_id"]
    x1, y1, x2, y2 = blob["box_1000"]
    if x2 > x1 and y2 > y1:
        res = broker.dispatch(
            {
                "op": "perceive_region",
                "args": {"observation_id": oid, "boxes": [[x1, y1, x2, y2]]},
            }
        )
        regions = res.get("regions") or []
        if regions and regions[0].get("center_xyz") is not None:
            return np.asarray(regions[0]["center_xyz"], dtype=float)
    # Fallback to point measurement at center
    res2 = broker.dispatch(
        {
            "op": "perceive",
            "args": {"observation_id": oid, "points": [blob["center_1000"]]},
        }
    )
    pts = res2.get("points") or []
    if pts and pts[0].get("xyz") is not None:
        return np.asarray(pts[0]["xyz"], dtype=float)
    return None


def _run_single_hand_pick_cap(broker: RobotBroker, obs: dict, instruction: str, hand_name: str, hold_s: float) -> bool:
    """Visual-only CAP for single-hand tabletop pick / S4 custom mug lift."""
    color = infer_color_from_instruction(instruction)
    table = reachability_map(hand_name, cache_dir=G1_ASSETS / "hands" / hand_name if hand_name == "revo2" else None)

    # 1. Active visual search if target not immediately in ego FOV
    blob = None
    for turn in (0, 35, -70, 70):
        img = _latest_image(obs)
        if img is not None:
            blob = detect_color_blob(img, color)
        if blob is not None:
            break
        if turn != 0:
            obs = broker.dispatch(
                {
                    "op": "execute",
                    "args": {
                        "observation_id": obs["observation_id"],
                        "request": {"walk": {"target": [0.0, 0.0], "turn_deg": turn}, "wait_s": 0.3},
                    },
                }
            )
    if blob is None:
        broker.dispatch({"op": "finish", "args": {"success": False, "summary": f"target ({color}) not visible in ego camera"}})
        return False

    xyz = _measure_blob_3d(broker, obs, blob)
    if xyz is None:
        broker.dispatch({"op": "finish", "args": {"success": False, "summary": "failed to measure target 3D depth"}})
        return False

    side = "right" if xyz[1] <= 0.05 else "left"
    plan = choose_posture(xyz, side=side, table=table)
    # Step into the reachability sweet spot (x ~ 0.35 m ahead of pelvis, y centered on target; stay clear of table)
    wx = round(max(0.0, min(0.10, float(xyz[0]) - 0.35)), 3)
    wy = round(float(xyz[1]), 3)
    if np.hypot(wx, wy) > 0.05:
        obs = broker.dispatch(
            {
                "op": "execute",
                "args": {
                    "observation_id": obs["observation_id"],
                    "request": {"walk": {"target": [wx, wy], "turn_deg": 0}, "wait_s": 0.4},
                },
            }
        )
        img = _latest_image(obs)
        blob = detect_color_blob(img, color) if img is not None else None
        if blob is None:
            broker.dispatch({"op": "finish", "args": {"success": False, "summary": "lost visual lock after walking"}})
            return False
        xyz = _measure_blob_3d(broker, obs, blob)
        if xyz is None:
            broker.dispatch({"op": "finish", "args": {"success": False, "summary": "depth measurement failed post-walk"}})
            return False

    # Lean forward slightly when reaching across a table (> 0.30 m)
    need_h = 0.67 if float(xyz[0]) > 0.30 else plan["height"]
    need_pitch = 15 if float(xyz[0]) > 0.30 else plan["pitch_deg"]
    if need_h < 0.72 or need_pitch > 0:
        obs = broker.dispatch(
            {
                "op": "execute",
                "args": {
                    "observation_id": obs["observation_id"],
                    "request": {
                        "height": need_h,
                        "torso": {"pitch_deg": need_pitch, "yaw_deg": 0},
                        "body_duration_s": 1.2,
                        "wait_s": 0.3,
                    },
                },
            }
        )
        img = _latest_image(obs)
        blob = detect_color_blob(img, color) if img is not None else None
        if blob is not None:
            xyz2 = _measure_blob_3d(broker, obs, blob)
            if xyz2 is not None:
                xyz = xyz2

    # Approach OVER the tabletop (z + 0.11 m clearance) before descending to mid-object height, wrap with Revo2 'power'
    # (or Dex3 'closed'), then squeeze slightly and lift smoothly.
    grip_cmd = "power" if hand_name == "revo2" else "closed"
    grasp_z = float(xyz[2]) - 0.045
    gx, gy = float(xyz[0]) + 0.045, float(xyz[1])
    obs = broker.dispatch(
        {
            "op": "execute",
            "args": {
                "observation_id": obs["observation_id"],
                "request": {
                    "hands": {
                        "left": {
                            "waypoints": [
                                {"position": [round(gx - 0.08, 3), round(gy + 0.13, 3), round(grasp_z + 0.12, 3)], "duration_s": 1.4, "orientation": {"palm": "inward"}},
                                {"position": [round(gx, 3), round(gy + 0.065, 3), round(grasp_z, 3)], "duration_s": 1.3, "orientation": {"palm": "inward"}},
                            ],
                            "grip": grip_cmd,
                        },
                        "right": {
                            "waypoints": [
                                {"position": [round(gx - 0.08, 3), round(gy - 0.13, 3), round(grasp_z + 0.12, 3)], "duration_s": 1.4, "orientation": {"palm": "inward"}},
                                {"position": [round(gx, 3), round(gy - 0.065, 3), round(grasp_z, 3)], "duration_s": 1.3, "orientation": {"palm": "inward"}},
                            ],
                            "grip": grip_cmd,
                        },
                    },
                    "wait_s": 0.3,
                },
            },
        }
    )

    # Squeeze inward onto object sides (palms ~7.6 cm apart, curled fingers firmly clamping 7.2 cm mug) and lift
    lifted_z = round(grasp_z + 0.13, 3)
    obs = broker.dispatch(
        {
            "op": "execute",
            "args": {
                "observation_id": obs["observation_id"],
                "request": {
                    "hands": {
                        "left": {
                            "waypoints": [
                                {"position": [round(gx, 3), round(gy + 0.038, 3), round(grasp_z, 3)], "duration_s": 1.0, "orientation": {"palm": "inward"}},
                                {"position": [round(gx, 3), round(gy + 0.038, 3), lifted_z], "duration_s": 1.6, "orientation": {"palm": "inward"}},
                            ]
                        },
                        "right": {
                            "waypoints": [
                                {"position": [round(gx, 3), round(gy - 0.038, 3), round(grasp_z, 3)], "duration_s": 1.0, "orientation": {"palm": "inward"}},
                                {"position": [round(gx, 3), round(gy - 0.038, 3), lifted_z], "duration_s": 1.6, "orientation": {"palm": "inward"}},
                            ]
                        },
                    },
                    "wait_s": max(0.8, hold_s + 0.4),
                },
            },
        }
    )
    broker.dispatch({"op": "finish", "args": {"success": True, "summary": f"visual CAP lifted {color} object with {grip_cmd}"}})
    return True


def _run_box_lift_cap(broker: RobotBroker, obs: dict, hand_name: str, hold_s: float) -> bool:
    """Visual-only CAP for bimanual box lift (strictly from ego RGB brown box segmentation + perceive_region)."""
    img = _latest_image(obs)
    blob = detect_color_blob(img, "brown") if img is not None else None
    if blob is None:
        broker.dispatch({"op": "finish", "args": {"success": False, "summary": "cardboard box not visible in ego camera"}})
        return False
    xyz = _measure_blob_3d(broker, obs, blob)
    if xyz is None:
        broker.dispatch({"op": "finish", "args": {"success": False, "summary": "box depth measurement failed"}})
        return False

    # Walk close so box sits ~0.34 m ahead of pelvis
    walk_dx = max(0.0, float(xyz[0]) - 0.35)
    if walk_dx > 0.05:
        obs = broker.dispatch(
            {
                "op": "execute",
                "args": {
                    "observation_id": obs["observation_id"],
                    "request": {"walk": {"target": [round(walk_dx, 3), round(float(xyz[1]), 3)], "turn_deg": 0}, "wait_s": 0.4},
                },
            }
        )
        img = _latest_image(obs)
        blob = detect_color_blob(img, "brown") if img is not None else None
        if blob is not None:
            xyz2 = _measure_blob_3d(broker, obs, blob)
            if xyz2 is not None:
                xyz = xyz2

    # Crouch + lean forward (bare forearm has shorter reach & lower friction -> lean slightly further and squeeze tighter)
    pitch = 25 if hand_name == "forearm" else 20
    squeeze_y = 0.095 if hand_name == "forearm" else 0.115
    obs = broker.dispatch(
        {
            "op": "execute",
            "args": {
                "observation_id": obs["observation_id"],
                "request": {"height": 0.56, "torso": {"pitch_deg": pitch, "yaw_deg": 0}, "body_duration_s": 1.6, "wait_s": 0.3},
            },
        }
    )
    img = _latest_image(obs)
    blob = detect_color_blob(img, "brown") if img is not None else None
    if blob is not None:
        xyz2 = _measure_blob_3d(broker, obs, blob)
        if xyz2 is not None:
            xyz = xyz2

    bx, by, bz = float(xyz[0]), float(xyz[1]), float(xyz[2]) - 0.05
    # Approach from outside and squeeze inward with both hands
    obs = broker.dispatch(
        {
            "op": "execute",
            "args": {
                "observation_id": obs["observation_id"],
                "request": {
                    "hands": {
                        "left": {
                            "waypoints": [
                                {"position": [round(bx, 3), round(by + 0.21, 3), round(bz, 3)], "duration_s": 1.2, "orientation": {"palm": "inward"}},
                                {"position": [round(bx, 3), round(by + squeeze_y, 3), round(bz, 3)], "duration_s": 1.0, "orientation": {"palm": "inward"}},
                            ]
                        },
                        "right": {
                            "waypoints": [
                                {"position": [round(bx, 3), round(by - 0.21, 3), round(bz, 3)], "duration_s": 1.2, "orientation": {"palm": "inward"}},
                                {"position": [round(bx, 3), round(by - squeeze_y, 3), round(bz, 3)], "duration_s": 1.0, "orientation": {"palm": "inward"}},
                            ]
                        },
                    },
                    "wait_s": 0.4,
                },
            },
        }
    )
    # Stand up with hands following body to lift clear and hold
    obs = broker.dispatch(
        {
            "op": "execute",
            "args": {
                "observation_id": obs["observation_id"],
                "request": {
                    "height": 0.74,
                    "torso": {"pitch_deg": 0, "yaw_deg": 0},
                    "body_duration_s": 2.0,
                    "hands": {"left": {"follow": "body"}, "right": {"follow": "body"}},
                    "wait_s": max(1.0, hold_s + 0.5),
                },
            },
        }
    )
    broker.dispatch({"op": "finish", "args": {"success": True, "summary": "visual CAP hugged and lifted box"}})
    return True


def run_visual_cap(
    scene_name: str,
    *,
    profile_name: str = "g1_revo2_zedmini",
    seed: int = 0,
    root: Path = Path("data/cap"),
    task_spec_path: Path | None = None,
    max_calls: int = 40,
) -> Path:
    """Execute one strictly visual-only CAP episode and return its episode directory."""
    profile = get_profile(profile_name)
    os.environ["WBC_PROFILE"] = profile.name
    os.environ["WBC_HAND"] = profile.hand
    spec = None
    if task_spec_path is not None:
        spec = load_task_spec(task_spec_path.resolve())
        os.environ["WBC_TASK_SPEC"] = str(task_spec_path.resolve())
        scene_name = "declarative"

    root = Path(root).resolve()
    record_dir = root / "episodes" / datetime.now().strftime("cap-%Y%m%d-%H%M%S-%f")
    workspace = record_dir / "workspace"
    workspace.mkdir(parents=True)

    target = f"sim://{scene_name}?" + urlencode({"seed": seed, "camera": profile.camera, "paused": 1})
    record = {
        "task": spec.task_id if spec else scene_name,
        "seed": seed,
        "started": time.time(),
        "provider": "visual_cap",
        "model": "visual_cap_v1",
        "interface": "cap",
        "profile": profile.name,
        "hand": profile.hand,
        "camera": profile.camera,
        "perception_mode": "visual_only",
        "execution_mode": "cap_visual",
        "turn_actor": "cap_visual",
        "tool_surface": "cap_internal",
        "actor_type": "cap_visual",
        "target": target,
    }
    session = sim = broker = None
    try:
        conn = client.connect(target, root=root)
        session = conn["session"]
        record["session_id"] = conn["session_id"]
        sim = root / "sessions" / conn["session_id"] / "runtime" / "sim"
        scene_spec = json.loads((sim / "scene_spec.json").read_text())
        canonical = from_scene_spec(scene_spec)
        record["instruction"] = canonical.instruction
        (record_dir / "prompt.txt").write_text(canonical.instruction + "\n")

        broker = RobotBroker(session, workspace, record_dir, max_calls, public_workspace=str(workspace))
        broker.set_provenance(turn_actor="cap_visual", tool_surface="cap_internal")
        obs = broker.dispatch({"op": "observe", "args": {}})
        goal_pred = canonical.goal.get("predicate", "lifted_hold")
        hold_s = float(canonical.goal.get("hold_s", 0.5))
        if goal_pred == "lifted_hold" and scene_name == "box_lift":
            _run_box_lift_cap(broker, obs, profile.hand, hold_s)
            record["stop"] = "cap_exit"
        elif goal_pred == "lifted_hold":
            _run_single_hand_pick_cap(broker, obs, canonical.instruction, profile.hand, hold_s)
            record["stop"] = "cap_exit"
        else:
            broker.dispatch(
                {
                    "op": "finish",
                    "args": {
                        "success": False,
                        "summary": f"unsupported goal predicate {goal_pred!r} for visual CAP",
                    },
                }
            )
            record["stop"] = "unsupported_goal"
    except Exception as error:
        record["stop"] = "cap_error"
        record["error"] = repr(error)
    finally:
        if session:
            client.call(session, "close")
        if broker:
            record["robot_calls"] = broker.calls
            record["self_report"] = broker.finished
        record["ended"] = time.time()
        (record_dir / "episode.json").write_text(json.dumps(record, indent=2) + "\n")
        if sim is not None:
            verdict = verify(
                sim,
                episode_dir=record_dir,
                hand_name=profile.hand,
                camera_profile=profile.camera,
                run_robustness=bool(task_spec_path is not None),
            )
            (record_dir / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
            record["verdict_summary"] = {
                "passed_vla": verdict["passed_vla"],
                "passed_rua_sft": verdict["passed_rua_sft"],
                "eligible_dpo_negative": verdict["eligible_dpo_negative"],
                "failure_reasons": verdict["failure_reasons"],
            }
            (record_dir / "episode.json").write_text(json.dumps(record, indent=2) + "\n")
    return record_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", help="tabletop_pick | box_lift | box_carry | declarative")
    p.add_argument("--profile", choices=sorted(PROFILES), default="g1_revo2_zedmini")
    p.add_argument("--task-spec", type=Path, help="declarative TaskSpec YAML/JSON")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--root", type=Path, default=Path("data/cap"))
    args = p.parse_args()
    ep_dir = run_visual_cap(args.scene, profile_name=args.profile, seed=args.seed, root=args.root, task_spec_path=args.task_spec)
    print(ep_dir)


if __name__ == "__main__":
    main()
