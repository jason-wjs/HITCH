"""Embodiment-decoupled layered deterministic verifier (V0-V5 + V_vis).

Produces a structured ``verdict.json`` that independently gates:
- Track 1 (VLA / Visuomotor): V0 & V1 & V2 & V3 & V_vis (plus verified sub-skill segments)
- Track 2 (RUA / VLM Agent): V0 & V1 & V2 & V3 & V4 & V_vis & visual_only perception
- DPO negative/recovery pool: V0 & V_vis & (not passed_rua_sft)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from wbc.core.layout import FPS, JOINTS, SIDES, WIRE_JOINTS
from wbc.eval.spec import TaskSpec, from_scene_spec
from wbc.paths import CHECKPOINT
from wbc.robot import eye as head
from wbc.robot.hands import HANDS, current_hand
from wbc.robot.model import set_fingers
from wbc_link_server.scenes.success import (
    LIFT,
    MARGIN,
    UPRIGHT,
    longest_hold,
    over,
    physics_log,
    safety,
    trailing_hold,
)


def _root_addresses(model: mujoco.MjModel) -> tuple[int, int]:
    """Return ``(qpos_adr, qvel_adr)`` of the robot's floating pelvis joint (handles native LocoManiLab offsets)."""
    for name in ("robot0_floating_base_joint", "floating_base_joint"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            return int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
    for bname in ("robot0_pelvis", "pelvis"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0 and model.body_jntnum[bid] > 0:
            jid = int(model.body_jntadr[bid])
            if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                return int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
    return 0, 0


def _final_finger_state(sim_dir: Path) -> dict[str, str]:
    cur = {"left": "open", "right": "open"}
    path = sim_dir / "fingers.jsonl"
    if not path.is_file():
        return cur
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for side in SIDES:
            if side in row:
                cur[side] = str(row[side])
    return cur


def _robot_safety_views(
    model: mujoco.MjModel, qpos_log: np.ndarray, qvel_log: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Build robot-centric [root(7), body(29)] views so native LocoManiLab logs never read scenery as the pelvis."""
    root_q, root_v = _root_addresses(model)
    body_q = []
    body_v = []
    for name in JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot0_{name}")
        if jid >= 0:
            body_q.append(int(model.jnt_qposadr[jid]))
            body_v.append(int(model.jnt_dofadr[jid]))
    if len(body_q) == len(JOINTS):
        rq = np.concatenate([qpos_log[:, root_q : root_q + 7], qpos_log[:, body_q]], axis=1)
        rv = (
            np.concatenate([qvel_log[:, root_v : root_v + 6], qvel_log[:, body_v]], axis=1)
            if qvel_log is not None
            else None
        )
        return rq, rv, root_q
    return qpos_log, qvel_log, root_q


def _resolve_target_geom(model: mujoco.MjModel, name: str) -> int | None:
    if not name:
        return None
    for cand in (f"{name}_geom", name):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, cand)
        if gid >= 0:
            return int(gid)
    # Fuzzy substring match for native benchmark object names (e.g. "apple")
    low = name.lower()
    for gid in range(model.ngeom):
        gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
        bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or "").lower()
        if (low in gname or low in bname) and (model.geom_contype[gid] or model.geom_conaffinity[gid]):
            return int(gid)
    return None


def _camera_params(model: mujoco.MjModel, camera_profile: str | None) -> tuple[np.ndarray, float, float, int, int, float]:
    """Return (torso_to_optical 4x4, fx, fy, width, height, min_depth_m)."""
    if camera_profile == "zed_mini":
        return (
            head.zed_mini_optical_in_torso(),
            head.ZED_MINI_FOCAL,
            head.ZED_MINI_FOCAL,
            head.ZED_MINI_WIDTH,
            head.ZED_MINI_HEIGHT,
            0.15,
        )
    if camera_profile == "d435":
        return (
            head.d435_optical_in_torso(),
            head.D435_FOCAL,
            head.D435_FOCAL,
            head.D435_WIDTH,
            head.D435_HEIGHT,
            0.28,
        )
    # Default d455 (use model's ego camera nominal pose in torso_link)
    try:
        cid = model.camera("ego").id
        rot = Rotation.from_quat(model.cam_quat[cid], scalar_first=True).as_matrix() @ head.OPTICAL_FROM_MUJOCO
        pose = np.eye(4)
        pose[:3, :3] = rot
        pose[:3, 3] = model.cam_pos[cid]
    except Exception:
        pose = head.optical_in_torso(head.Eye())
    return pose, head.FOCAL, head.FOCAL, head.WIDTH, head.HEIGHT, 0.15


def _subtree_bodies(model: mujoco.MjModel, root_bid: int) -> set[int]:
    bodies = {int(root_bid)}
    changed = True
    while changed:
        changed = False
        for b in range(model.nbody):
            if b not in bodies and int(model.body_parentid[b]) in bodies:
                bodies.add(b)
                changed = True
    return bodies


def _resolve_geom_from_targets(model: mujoco.MjModel, targets: dict, role: str) -> int | None:
    if not targets:
        return None
    objs = targets.get("objects") or {}
    if role and role in objs:
        entry = objs[role]
        for gname in entry.get("geoms") or []:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                return int(gid)
        bname = entry.get("body", "")
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            sub = _subtree_bodies(model, bid)
            for g in range(model.ngeom):
                if int(model.geom_bodyid[g]) in sub and (model.geom_contype[g] or model.geom_conaffinity[g]):
                    return int(g)
            for g in range(model.ngeom):
                if int(model.geom_bodyid[g]) in sub:
                    return int(g)
    art = targets.get("articulated")
    role_low = (role or "").lower()
    if isinstance(art, dict) and (
        not role
        or role == art.get("joint")
        or role == art.get("body")
        or role_low in (art.get("category") or "").lower()
        or role_low in (art.get("lang") or "").lower()
        or role_low in ("drawer", "cabinet", "door", "sidetable", "box")
    ):
        for gname in art.get("geoms") or []:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                return int(gid)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, art.get("body", ""))
        if bid >= 0:
            sub = _subtree_bodies(model, bid)
            for g in range(model.ngeom):
                if int(model.geom_bodyid[g]) in sub:
                    return int(g)
    return None


def _geom_half_extents(model: mujoco.MjModel, gid: int) -> np.ndarray:
    gtype = int(model.geom_type[gid])
    raw = np.asarray(model.geom_size[gid], float)
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return np.array([raw[0], raw[0], raw[0]])
    if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        return np.array([raw[0], raw[0], raw[1]])
    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH) or np.linalg.norm(raw) < 1e-4:
        r = float(model.geom_rbound[gid]) if gid < len(model.geom_rbound) else 0.04
        r = float(np.clip(r * 0.65, 0.025, 0.22)) if r > 1e-4 else 0.04
        return np.array([r, r, r])
    return raw


def resolve_target_geoms(
    model: mujoco.MjModel,
    target_gid: int,
    scene_targets: dict | None = None,
    role: str = "",
    *,
    collision_only: bool = False,
) -> list[int]:
    """Return all semantic geoms for ``target_gid``/``role`` without matching unrelated ``worldbody`` geoms."""
    gids: set[int] = {int(target_gid)}
    root_bodies: set[int] = set()
    if scene_targets:
        objs = scene_targets.get("objects") or {}
        if role and role in objs:
            entry = objs[role]
            for gname in entry.get("geoms") or []:
                g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
                if g >= 0:
                    gids.add(int(g))
            if entry.get("body"):
                rb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(entry["body"]))
                if rb > 0:
                    root_bodies.add(int(rb))
        art = scene_targets.get("articulated")
        if isinstance(art, dict) and (not role or role in (art.get("joint"), art.get("body")) or role.lower() in (art.get("category") or "").lower()):
            for gname in art.get("geoms") or []:
                g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
                if g >= 0:
                    gids.add(int(g))
            if art.get("body"):
                rb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(art["body"]))
                if rb > 0:
                    root_bodies.add(int(rb))
    target_bid = int(model.geom_bodyid[target_gid])
    if not root_bodies and target_bid > 0:
        root_bodies.add(target_bid)
        parent_bid = int(model.body_parentid[target_bid])
        # Climb to a geom-free parent container only when no explicit semantic body resolved for this target
        if parent_bid > 0 and int(model.body_geomnum[parent_bid]) == 0:
            root_bodies.add(parent_bid)
    if root_bodies:
        sub: set[int] = set()
        for rb in root_bodies:
            sub.update(_subtree_bodies(model, rb))
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) in sub:
                gids.add(int(g))
    if collision_only:
        coll = sorted(g for g in gids if model.geom_contype[g] or model.geom_conaffinity[g])
        return coll if coll else [int(target_gid)]
    return sorted(gids)


def _evaluate_visibility_stage(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos_log: np.ndarray,
    target_gid: int,
    sample_indices: list[int],
    camera_profile: str | None,
    policy: dict,
    *,
    target_geom_set: set[int] | None = None,
    min_ratio_key: str = "min_approach_visible_ratio",
    default_min_ratio: float = 0.80,
    last_k_key: str = "last_k_frames",
    default_last_k: int = 5,
    allow_search_prefix: bool = False,
    min_lockon_s: float = 0.8,
    fps: float = float(FPS),
    times: np.ndarray | None = None,
) -> dict:
    """Staged continuous V_vis: require sustained unoccluded visibility and strict last-k continuity."""
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    if torso_id < 0:
        torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_torso_link")
    torso_to_opt, fx, fy, width, height, min_depth = _camera_params(model, camera_profile)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    margin = float(policy.get("central_margin", 0.02))
    min_px = float(policy.get("min_visible_px", 40))
    min_dr = float(policy.get("min_valid_depth_ratio", 0.25))
    min_ratio = float(policy.get(min_ratio_key, default_min_ratio))
    last_k = max(1, int(policy.get(last_k_key, default_last_k)))

    half = _geom_half_extents(model, target_gid)
    valid_target_gids = (
        set(target_geom_set)
        if target_geom_set is not None
        else set(resolve_target_geoms(model, target_gid))
    )
    corners_local = np.array(
        [[sx * half[0], sy * half[1], sz * half[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        + [
            [half[0], 0.0, 0.0],
            [-half[0], 0.0, 0.0],
            [0.0, half[1], 0.0],
            [0.0, -half[1], 0.0],
            [0.0, 0.0, half[2]],
            [0.0, 0.0, -half[2]],
            [0.0, 0.0, 0.0],
        ]
    )

    best_px = 0.0
    best_depth_ratio = 0.0
    best_unoccluded_ratio = 0.0
    best_frame = -1
    in_fov_frames = 0
    frame_flags: list[bool] = []
    geom_hit = np.zeros(1, dtype=np.int32)
    body_exclude = int(torso_id)

    for idx in sample_indices:
        data.qpos[:] = qpos_log[idx]
        mujoco.mj_kinematics(model, data)
        t_world = np.eye(4)
        t_world[:3, :3] = data.xmat[torso_id].reshape(3, 3)
        t_world[:3, 3] = data.xpos[torso_id]
        cam_world = t_world @ torso_to_opt
        cam_origin = cam_world[:3, 3].copy()
        world_to_cam = np.linalg.inv(cam_world)

        g_rot = data.geom_xmat[target_gid].reshape(3, 3)
        g_pos = data.geom_xpos[target_gid]
        pts_world = (corners_local @ g_rot.T) + g_pos
        pts_cam = (pts_world @ world_to_cam[:3, :3].T) + world_to_cam[:3, 3]
        zs = pts_cam[:, 2]
        valid = (zs >= min_depth) & (zs <= 4.5)
        if not np.any(valid):
            frame_flags.append(False)
            continue
        us = fx * (pts_cam[:, 0] / np.where(valid, zs, 1.0)) + cx
        vs = fy * (pts_cam[:, 1] / np.where(valid, zs, 1.0)) + cy
        in_x = valid & (us >= margin * width) & (us <= (1.0 - margin) * width)
        in_y = valid & (vs >= margin * height) & (vs <= (1.0 - margin) * height)
        in_frame = in_x & in_y
        if not np.any(in_frame):
            frame_flags.append(False)
            continue

        unoccluded = np.zeros(len(pts_world), dtype=bool)
        for pi in np.where(in_frame)[0]:
            vec = pts_world[pi] - cam_origin
            dist = float(np.linalg.norm(vec))
            if dist < 1e-4:
                continue
            direction = vec / dist
            hit_dist = mujoco.mj_ray(model, data, cam_origin, direction, None, 1, body_exclude, geom_hit)
            hit_g = int(geom_hit[0])
            if (hit_g in valid_target_gids) or (hit_dist < 0) or (hit_dist >= dist - 0.025):
                unoccluded[pi] = True

        n_in = int(np.sum(in_frame))
        n_unocc = int(np.sum(unoccluded))
        unocc_ratio = n_unocc / max(1, n_in)
        if n_unocc == 0:
            frame_flags.append(False)
            continue

        u_vis = np.clip(us[unoccluded], 0, width)
        v_vis = np.clip(vs[unoccluded], 0, height)
        u_span = max(1.0, float(u_vis.max() - u_vis.min()))
        v_span = max(1.0, float(v_vis.max() - v_vis.min()))
        if n_unocc == 1:
            r_px = fx * float(np.mean(half)) / float(zs[unoccluded][0])
            est_px = float(np.pi * r_px * r_px * unocc_ratio)
        else:
            est_px = u_span * v_span * unocc_ratio
        depth_ratio = float(np.mean(valid))
        frame_ok = bool(est_px >= min_px and depth_ratio >= min_dr and unocc_ratio > 0.0)
        frame_flags.append(frame_ok)
        if frame_ok:
            in_fov_frames += 1
        if est_px > best_px:
            best_px = est_px
            best_depth_ratio = depth_ratio
            best_unoccluded_ratio = unocc_ratio
            best_frame = int(idx)

    total = max(1, len(frame_flags))
    vis_ratio = sum(1 for f in frame_flags if f) / total
    has_enough_tail = len(frame_flags) >= last_k
    last_k_visible = bool(has_enough_tail and all(frame_flags[-last_k:]))

    # Distinguish active yaw-search prefix from post-lock-on tracking when enabled (pre_grasp):
    # Compute durations from recorded simulation timestamps (immune to paused/repeated frames).
    def _span_s(i0: int, i1: int) -> float:
        if times is not None and len(times) > max(i0, i1):
            return max(0.0, float(times[i1] - times[i0]))
        return max(0.0, float(i1 - i0) / max(float(fps), 1.0))

    window_dur_s = _span_s(sample_indices[0], sample_indices[-1]) if len(sample_indices) >= 2 else 0.0
    lockon_ratio = vis_ratio
    lockon_dur_s = 0.0
    if allow_search_prefix and any(frame_flags) and len(sample_indices) == len(frame_flags):
        first_pos = next(i for i, flag in enumerate(frame_flags) if flag)
        lock_flags = frame_flags[first_pos:]
        lockon_ratio = sum(1 for f in lock_flags if f) / max(1, len(lock_flags))
        lockon_dur_s = _span_s(sample_indices[first_pos], sample_indices[-1])
        # For immediate-reach short episodes (< min_lockon_s) visible from frame 0, require full-window
        # visibility and positive elapsed sim time; whenever a blind prefix precedes lock-on or the window
        # is >= min_lockon_s, enforce the full min_lockon_s duration strictly.
        if first_pos == 0 and sample_indices[0] == 0 and window_dur_s < float(min_lockon_s):
            min_req_s = max(0.20, window_dur_s * 0.90)
        else:
            min_req_s = float(min_lockon_s)
        ratio_ok = bool(lockon_dur_s >= min_req_s and lockon_ratio >= min_ratio)
    else:
        ratio_ok = bool(vis_ratio >= min_ratio and (times is None or window_dur_s > 0.0))

    passed = bool(
        best_px >= min_px
        and best_depth_ratio >= min_dr
        and best_unoccluded_ratio > 0.0
        and ratio_ok
        and last_k_visible
        and in_fov_frames > 0
    )
    return {
        "passed": passed,
        "camera_profile": camera_profile or "d455",
        "max_visible_px": round(float(best_px), 1),
        "valid_depth_ratio": round(float(best_depth_ratio), 3),
        "unoccluded_ratio": round(float(best_unoccluded_ratio), 3),
        "visible_frame_ratio": round(float(vis_ratio), 3),
        "lockon_visible_ratio": round(float(lockon_ratio), 3),
        "lockon_duration_s": round(float(lockon_dur_s), 3),
        "last_k_visible": last_k_visible,
        "last_k_checked": int(min(last_k, len(frame_flags))),
        "samples_checked": int(len(frame_flags)),
        "in_fov_frames": int(in_fov_frames),
        "best_frame": best_frame,
        "thresholds": {
            "min_visible_px": min_px,
            "min_valid_depth_ratio": min_dr,
            "min_visible_ratio": min_ratio,
            "min_lockon_s": float(min_lockon_s) if allow_search_prefix else 0.0,
            "last_k_frames": last_k,
        },
    }


def _evaluate_pacing(
    robot_qpos: np.ndarray,
    robot_qvel: np.ndarray | None,
    time: np.ndarray,
    policy: dict,
    *,
    execution_mode: str = "unknown",
) -> dict:
    """V_pace: detect unnatural pauses/stalls and velocity spikes inside the active manipulation span."""
    n = len(time)
    if n < 3:
        return {
            "passed": True,
            "active_dead_time_ratio": 0.0,
            "max_active_stall_s": 0.0,
            "p95_to_median_speed": 1.0,
            "execution_mode": execution_mode,
        }
    use_qvel = robot_qvel is not None and float(np.max(np.abs(robot_qvel))) > 1e-6
    dt = np.maximum(np.diff(time), 1e-4)
    if use_qvel and robot_qvel is not None:
        j_speed = np.max(np.abs(robot_qvel[:, 6:]), axis=1)
        r_speed = np.linalg.norm(robot_qvel[:, :3], axis=1)
    else:
        j_speed = np.r_[0.0, np.max(np.abs(np.diff(robot_qpos[:, 7:], axis=0)) / dt[:, None], axis=1)]
        r_speed = np.r_[0.0, np.linalg.norm(np.diff(robot_qpos[:, :3], axis=0) / dt[:, None], axis=1)]

    combined = np.maximum(j_speed, r_speed * 2.0)
    moving = (j_speed > 0.03) | (r_speed > 0.012)
    moving_idx = np.where(moving)[0]
    if len(moving_idx) < 2:
        return {
            "passed": True,
            "active_dead_time_ratio": 0.0,
            "max_active_stall_s": 0.0,
            "p95_to_median_speed": 1.0,
            "execution_mode": execution_mode,
        }
    lo, hi = int(moving_idx[0]), int(moving_idx[-1])
    span_moving = moving[lo : hi + 1]
    span_time = time[lo : hi + 1]
    span_dur = max(float(span_time[-1] - span_time[0]), 1e-3)

    # Measure continuous idle stalls > 0.5 s strictly inside [lo, hi] (excluding terminal hold)
    max_stall_s = 0.0
    dead_s = 0.0
    in_idle = False
    idle_start = 0
    for i, mflag in enumerate(span_moving):
        if not mflag:
            if not in_idle:
                in_idle = True
                idle_start = i
        elif in_idle:
            dur = float(span_time[i] - span_time[idle_start])
            if dur > 0.5:
                dead_s += dur
                max_stall_s = max(max_stall_s, dur)
            in_idle = False

    dead_ratio = dead_s / span_dur
    active_speeds = combined[moving_idx]
    med_speed = max(float(np.median(active_speeds)), 0.05)
    p95_speed = float(np.percentile(active_speeds, 95))
    ratio = p95_speed / med_speed

    is_scripted = execution_mode in ("robot_dev_teacher", "cap", "cap_visual", "visual_cap", "hybrid")
    max_dead = float(policy.get("max_active_dead_time_ratio", 0.15)) if is_scripted else 1.0
    max_stall = float(policy.get("max_active_stall_s", 2.5)) if is_scripted else 60.0
    max_ratio = float(policy.get("max_p95_to_median_speed", 8.0))
    passed = bool(dead_ratio <= max_dead and max_stall_s <= max_stall and ratio <= max_ratio)
    return {
        "passed": passed,
        "execution_mode": execution_mode,
        "active_dead_time_ratio": round(float(dead_ratio), 3),
        "max_active_stall_s": round(float(max_stall_s), 3),
        "p95_to_median_speed": round(float(ratio), 3),
        "thresholds": {
            "max_active_dead_time_ratio": max_dead,
            "max_active_stall_s": max_stall,
            "max_p95_to_median_speed": max_ratio,
        },
    }


def inspect_provenance(episode_dir: Path | None, ep_meta: dict) -> dict:
    """Inspect 4-field provenance using a strict allowlist (fail-closed for Track 2 RUA SFT/DPO)."""
    perception_mode = ep_meta.get("perception_mode")
    execution_mode = str(ep_meta.get("execution_mode") or ep_meta.get("actor_type") or "unknown")
    ep_surface = ep_meta.get("tool_surface")
    surfaces: set[str] = set()
    actors: set[str] = set()
    if ep_surface:
        surfaces.add(str(ep_surface))
    if ep_meta.get("turn_actor"):
        actors.add(str(ep_meta["turn_actor"]))

    request_count = 0
    all_requests_public = True
    has_robot_log = False
    if episode_dir is not None:
        rlog = Path(episode_dir) / "robot.jsonl"
        if rlog.is_file():
            has_robot_log = True
            for line in rlog.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                rsurf = row.get("tool_surface")
                if rsurf:
                    surfaces.add(str(rsurf))
                if row.get("turn_actor"):
                    actors.add(str(row["turn_actor"]))
                if row.get("event") == "request" or ("op" in row and "event" not in row):
                    request_count += 1
                    if rsurf != "public_mcp":
                        all_requests_public = False

    ep_iface = ep_meta.get("interface")
    ep_actor = str(ep_meta.get("actor_type") or "")
    forbidden_surfaces = {"privileged_teacher", "cap_internal", "python_api"}
    forbidden_execs = {"robot_dev_teacher", "semi_privileged_teacher", "cap", "cap_visual", "visual_cap"}
    mcp_iface_ok = (ep_iface == "mcp") if episode_dir is not None else (ep_iface in (None, "mcp"))
    actor_ok = (ep_actor == "llm_mcp" or (not ep_actor and execution_mode == "llm")) and ("python" not in ep_actor.lower()) and ("cap" not in ep_actor.lower())
    has_privileged = bool(
        (surfaces & {"privileged_teacher", "cap_internal"})
        or execution_mode in forbidden_execs
        or perception_mode == "privileged_teacher"
    )
    # Strict allowlist: episode metadata MUST declare interface=="mcp", public_mcp, visual_only, and LLM actor,
    # and robot.jsonl MUST exist with >=1 decision row where EVERY decision row explicitly declares tool_surface == "public_mcp".
    requests_ok = (has_robot_log and request_count > 0 and all_requests_public) if episode_dir is not None else True
    all_turns_public_mcp = bool(
        (not has_privileged)
        and mcp_iface_ok
        and actor_ok
        and (not (surfaces & forbidden_surfaces))
        and perception_mode == "visual_only"
        and ep_surface == "public_mcp"
        and requests_ok
        and (not surfaces or surfaces == {"public_mcp"})
    )
    return {
        "execution_mode": execution_mode,
        "perception_mode": perception_mode,
        "tool_surfaces": sorted(surfaces),
        "turn_actors": sorted(actors),
        "request_count": request_count,
        "has_privileged": has_privileged,
        "all_turns_public_mcp": all_turns_public_mcp,
    }


_inspect_provenance = inspect_provenance


def _evaluate_robustness(
    sim_dir: Path,
    model_path: Path,
    qpos_log: np.ndarray,
    qvel_log: np.ndarray | None,
    target_gid: int,
    hand,
    policy: dict,
) -> dict:
    """V5: active-control perturbation replay over mass/friction uncertainty bounds (for Real2Sim assets)."""
    mass_lo, mass_hi = policy.get("mass_scale", [0.85, 1.15])
    fric_lo, fric_hi = policy.get("friction_scale", [0.85, 1.15])
    samples = [
        (mass_lo, fric_lo),
        (mass_hi, fric_lo),
        (mass_lo, fric_hi),
        (mass_hi, fric_hi),
    ]
    # Load final finger states and body targets so powered grasps stay actuated during perturbation
    final_fingers = _final_finger_state(sim_dir)
    body_target = None
    chunks = sorted(sim_dir.glob("physics_*.npz"))
    if chunks:
        with np.load(chunks[-1], allow_pickle=False) as ch:
            if "target" in ch and len(ch["target"]) > 0:
                body_target = np.asarray(ch["target"][-1], dtype=float)

    # Load canonical per-joint PD gains from CHECKPOINT/deploy.yaml so replay matches real controller stiffness
    import yaml

    kp_vec = np.full(len(JOINTS), 25.0, dtype=float)
    kd_vec = np.full(len(JOINTS), 1.5, dtype=float)
    deploy_yaml = CHECKPOINT / "deploy.yaml"
    if deploy_yaml.is_file():
        spec_d = yaml.safe_load(deploy_yaml.read_text())
        wire_kp = dict(zip(WIRE_JOINTS, spec_d["action"]["kps"], strict=True))
        wire_kd = dict(zip(WIRE_JOINTS, spec_d["action"]["kds"], strict=True))
        kp_vec = np.array([float(wire_kp[n]) for n in JOINTS], dtype=float)
        kd_vec = np.array([float(wire_kd[n]) for n in JOINTS], dtype=float)

    results = []
    for m_scale, f_scale in samples:
        m = mujoco.MjModel.from_xml_path(str(model_path))
        bid = int(m.geom_bodyid[target_gid])
        m.body_mass[bid] *= m_scale
        m.body_inertia[bid] *= m_scale
        m.geom_friction[target_gid, 0] *= f_scale
        d = mujoco.MjData(m)
        d.qpos[:] = qpos_log[-1]
        if qvel_log is not None:
            d.qvel[:] = qvel_log[-1]
        for side in SIDES:
            set_fingers(m, d, side, final_fingers.get(side, "open"), hand=hand)
        mujoco.mj_forward(m, d)
        z0 = float(d.geom_xpos[target_gid, 2])
        root_q, root_v = _root_addresses(m)
        root_pose = qpos_log[-1, root_q : root_q + 7].copy()
        qadr = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        valid_body = all(j >= 0 for j in qadr)
        if valid_body:
            qa = np.array([int(m.jnt_qposadr[j]) for j in qadr])
            va = np.array([int(m.jnt_dofadr[j]) for j in qadr])
            use_target = body_target is not None and len(body_target) == len(JOINTS) and np.linalg.norm(body_target) > 1e-4
            hold_q = body_target if use_target else qpos_log[-1, qa].copy()
        for _ in range(50):
            # Hold pelvis root stationary (standing in for 50 Hz HEFT balance) while arms/fingers/object
            # evolve with the real deploy.yaml PD gains under perturbed mass & friction.
            d.qpos[root_q : root_q + 7] = root_pose
            d.qvel[root_v : root_v + 6] = 0.0
            if valid_body:
                torque = kp_vec * (hold_q - d.qpos[qa]) - kd_vec * d.qvel[va]
                d.ctrl[: len(JOINTS)] = np.clip(
                    torque, m.actuator_ctrlrange[: len(JOINTS), 0], m.actuator_ctrlrange[: len(JOINTS), 1]
                )
            mujoco.mj_step(m, d)
        z1 = float(d.geom_xpos[target_gid, 2])
        stable = bool(np.isfinite(d.qpos).all() and abs(z1 - z0) <= 0.04)
        results.append(
            {
                "mass_scale": m_scale,
                "friction_scale": f_scale,
                "z_drift_m": round(abs(z1 - z0), 4),
                "stable": stable,
            }
        )
    rate = sum(1 for r in results if r["stable"]) / len(results)
    return {"passed": rate >= 0.75, "robust_pass_rate": round(rate, 3), "samples": results}


def _has_floating_base(model: mujoco.MjModel) -> bool:
    for name in ("robot0_floating_base_joint", "floating_base_joint"):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0:
            return True
    for bname in ("robot0_pelvis", "pelvis"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0 and model.body_jntnum[bid] > 0:
            jid = int(model.body_jntadr[bid])
            if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                return True
    return False


def evaluate_semantic_and_causal_prefix(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos_log: np.ndarray,
    time: np.ndarray,
    target_gid: int | None,
    target_geom_set: set[int] | None,
    cam_id: str | None,
    spec: TaskSpec,
    *,
    episode_dir: Path | None = None,
    ep_meta: dict | None = None,
    sim_dir: Path | None = None,
) -> tuple[dict, dict]:
    """Evaluate ``v_semantic`` (initial instruction-pose compliance) and ``v_causal_prefix`` (no blind oracle leakage)."""
    from wbc.dev.causal_dr import check_landmark_visibility, parse_strict_sweep_dir, support_column_geoms

    dr_policy = dict(spec.dr_policy or {})
    approach_landmark = str(dr_policy.get("approach_landmark", "target"))
    max_bearing = dr_policy.get("max_initial_bearing_deg")
    allow_sweep = bool(dr_policy.get("allow_out_of_fov_sweep", True))
    meta = ep_meta or {}
    conflicting_sweep_dir = False
    try:
        parsed_policy_sweep = parse_strict_sweep_dir(dr_policy.get("sweep_dir", 1), allow_none=False)
        assert parsed_policy_sweep is not None
        sweep_dir = parsed_policy_sweep
    except ValueError:
        sweep_dir = 1
        conflicting_sweep_dir = True
    try:
        parsed_meta_sweep = parse_strict_sweep_dir(meta.get("sweep_dir"), allow_none=True)
    except ValueError:
        conflicting_sweep_dir = True
    else:
        if parsed_meta_sweep is not None and parsed_meta_sweep != sweep_dir:
            conflicting_sweep_dir = True
    max_pre_lockon_ratio = float(dr_policy.get("max_pre_lockon_ratio", 0.55))
    dr_mode = meta.get("dr_mode")

    n = len(qpos_log)
    if target_gid is None or n == 0:
        v_sem = {
            "passed": False,
            "unresolved_target": True,
            "initial_bearing_deg": None,
            "initial_dist_xy_m": None,
            "initial_landmark_visible": False,
            "approach_landmark": approach_landmark,
            "max_initial_bearing_deg": float(max_bearing) if max_bearing is not None else None,
            "dr_mode": dr_mode,
            "violations": ["v_semantic:target_geom_unresolved"],
        }
        v_cau = {
            "passed": False,
            "unresolved_target": True,
            "started_out_of_fov": False,
            "first_visible_idx": None,
            "pre_lockon_s": 0.0,
            "pre_lockon_ratio": 0.0,
            "sweep_dir": sweep_dir,
            "observed_turn_dir": 0,
            "net_pre_lockon_dyaw_deg": 0.0,
            "max_pre_lockon_xy_disp_m": 0.0,
            "first_turn_deg": None,
            "first_walk_target": None,
            "sign_matches_oracle_bearing": None,
            "violations": ["v_causal:target_geom_unresolved"],
        }
        return v_sem, v_cau

    tset = (
        {int(g) for g in target_geom_set}
        if target_geom_set
        else set(resolve_target_geoms(model, int(target_gid)))
    )

    data.qpos[:] = qpos_log[0]
    mujoco.mj_kinematics(model, data)
    col_gids_cache = None
    if approach_landmark == "support_footprint":
        tpos0 = np.mean([data.geom_xpos[g] for g in sorted(tset)], axis=0)
        col_gids_cache = support_column_geoms(model, data, tpos0, exclude_gids=tset)

    vis0 = check_landmark_visibility(
        model,
        data,
        int(target_gid),
        tset,
        cam_id,
        mode=approach_landmark,
        col_gids_cache=col_gids_cache,
    )
    initial_bearing_deg = float(vis0["bearing_deg"])
    initial_dist_xy_m = float(vis0["dist_xy_m"])
    initial_landmark_visible = bool(vis0["visible"])

    sem_violations: list[str] = []
    if max_bearing is not None and (abs(initial_bearing_deg) > float(max_bearing) or not initial_landmark_visible):
        sem_violations.append("v_semantic:initial_bearing_or_visibility_exceeded")
    if dr_mode == "in_fov" and not initial_landmark_visible:
        sem_violations.append("v_semantic:in_fov_mode_started_blind")
    if dr_mode == "out_of_fov" and initial_landmark_visible:
        sem_violations.append("v_semantic:out_of_fov_mode_started_visible")

    v_semantic = {
        "passed": len(sem_violations) == 0,
        "initial_bearing_deg": round(initial_bearing_deg, 2),
        "initial_dist_xy_m": round(initial_dist_xy_m, 3),
        "initial_landmark_visible": initial_landmark_visible,
        "approach_landmark": approach_landmark,
        "max_initial_bearing_deg": float(max_bearing) if max_bearing is not None else None,
        "dr_mode": dr_mode,
        "violations": sem_violations,
    }

    # Coalesce only equal-time, equal-pose consecutive rows; reject negative, nonfinite, backward, or stalled moving clocks.
    orig_time = np.asarray(time, dtype=float)
    time_valid = len(orig_time) == n and bool(np.all(np.isfinite(orig_time))) and bool(np.all(orig_time >= -1e-9))
    stalled_clock = not time_valid
    keep_indices = [0]
    if time_valid:
        for i in range(1, n):
            dt_i = float(orig_time[i] - orig_time[i - 1])
            pose_changed = bool(np.max(np.abs(qpos_log[i] - qpos_log[i - 1])) > 1e-4)
            if dt_i < -1e-9:
                stalled_clock = True
                keep_indices.append(i)
            elif abs(dt_i) <= 1e-9:
                if pose_changed:
                    stalled_clock = True
                    keep_indices.append(i)
            else:
                keep_indices.append(i)
    else:
        keep_indices = list(range(n))

    if initial_landmark_visible:
        base_viols: list[str] = []
        if conflicting_sweep_dir:
            base_viols.append("v_causal:conflicting_sweep_dir")
        if stalled_clock:
            base_viols.append("v_causal:stalled_or_nonmonotonic_clock")
        v_causal = {
            "passed": len(base_viols) == 0,
            "started_out_of_fov": False,
            "first_visible_idx": 0,
            "pre_lockon_s": 0.0,
            "pre_lockon_ratio": 0.0,
            "sweep_dir": sweep_dir,
            "observed_turn_dir": 0,
            "net_pre_lockon_dyaw_deg": 0.0,
            "max_pre_lockon_xy_disp_m": 0.0,
            "first_turn_deg": None,
            "first_walk_target": None,
            "request_alignment": "not_applicable",
            "sign_matches_oracle_bearing": None,
            "violations": base_viols,
        }
        return v_semantic, v_causal

    q_eff = qpos_log[keep_indices]
    t_eff = orig_time[keep_indices] if time_valid else np.zeros(len(q_eff), dtype=float)
    n_eff = len(q_eff)

    orig_vis_cache: dict[int, bool] = {0: initial_landmark_visible}

    def _vis_at_orig(idx: int) -> bool:
        if idx not in orig_vis_cache:
            data.qpos[:] = qpos_log[idx]
            mujoco.mj_kinematics(model, data)
            orig_vis_cache[idx] = bool(
                check_landmark_visibility(
                    model,
                    data,
                    int(target_gid),
                    tset,
                    cam_id,
                    mode=approach_landmark,
                    col_gids_cache=col_gids_cache,
                )["visible"]
            )
        return orig_vis_cache[idx]

    # Parse append-only robot.jsonl once (prefer camera_frame from session observation.json, then broker obs_frame, then ep_meta).
    exec_requests: list[tuple[int | None, str | None, dict]] = []
    exec_durs: dict[int, float | None] = {}
    exec_out_obs: dict[int, str] = {}
    exec_moved: dict[int, bool] = {}
    captured_obs_events: list[tuple[int, str]] = []
    captured_obs_order: list[str] = []
    failed_obs_ids: set[str] = set()
    session_obs_frames: dict[str, int | None] = {}
    broker_obs_frames: dict[str, int | None] = {}
    broker_obs_times: dict[str, float | None] = {}
    req_ops: dict[int, str] = {}
    session_obs_dir: Path | None = None
    if sim_dir is not None:
        cand_obs_dir = Path(sim_dir).resolve().parent.parent / "observations"
        if cand_obs_dir.is_dir():
            session_obs_dir = cand_obs_dir

    def _load_session_obs_frame(oid: str) -> None:
        if session_obs_dir is None or oid in session_obs_frames:
            return
        obs_path = session_obs_dir / oid / "observation.json"
        if not obs_path.is_file():
            session_obs_frames[oid] = None
            failed_obs_ids.add(oid)
            return
        try:
            obs_doc = json.loads(obs_path.read_text())
        except Exception:
            session_obs_frames[oid] = None
            failed_obs_ids.add(oid)
            return
        cf = obs_doc.get("camera_frame")
        if not isinstance(cf, bool) and isinstance(cf, (int, np.integer)) and 0 <= int(cf) <= n:
            cf_i = int(cf)
            # Rendered FrameRing camera_frame F maps to 0-based physics_log row F - 1 for F > 0.
            session_obs_frames[oid] = cf_i - 1 if cf_i > 0 else 0
        else:
            session_obs_frames[oid] = None
            failed_obs_ids.add(oid)
        if obs_doc.get("vision_error") or not (session_obs_dir / oid / "rgb.png").is_file():
            failed_obs_ids.add(oid)

    if episode_dir is not None:
        rlog = Path(episode_dir) / "robot.jsonl"
        if rlog.is_file():
            for line in rlog.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                ev = row.get("event")
                seq = row.get("sequence")
                seq_int = int(seq) if (seq is not None and not isinstance(seq, bool)) else None
                if ev == "request":
                    payload = row.get("payload") or {}
                    pop = payload.get("op")
                    if seq_int is not None and isinstance(pop, str):
                        req_ops[seq_int] = pop
                    if pop == "execute":
                        args_d = payload.get("args") or {}
                        req_body = args_d.get("request") or {}
                        obs_in = args_d.get("observation_id")
                        if isinstance(req_body, dict):
                            exec_requests.append((seq_int, str(obs_in) if obs_in else None, req_body))
                elif ev == "result" and seq_int is not None:
                    res_obj = row.get("result") or {}
                    data_obj = res_obj.get("data") or {}
                    calls = data_obj.get("calls") or []
                    exec_moved[seq_int] = bool(res_obj.get("moved", True))
                    refused = bool(data_obj.get("refused"))
                    plan_by_id: dict[str, float] = {}
                    executed_runs: list[tuple[str, str]] = []
                    wait_final: dict[str, tuple[str | None, float | None]] = {}
                    last_wait_key = "__default__"
                    has_unproved_op = False
                    call_obs_id: str | None = None
                    call_obs_res: dict | None = None
                    for c in calls:
                        if not isinstance(c, dict):
                            continue
                        cop = c.get("op")
                        cres = c.get("result") or {}
                        cargs = c.get("args") or {}
                        c_err = bool(c.get("error") or (isinstance(cres, dict) and cres.get("error")))
                        if cop == "plan":
                            d_val = cres.get("duration_s")
                            if (
                                not c_err
                                and cres.get("state") in (None, "ready")
                                and d_val is not None
                                and not isinstance(d_val, bool)
                                and math.isfinite(float(d_val))
                                and float(d_val) >= 0.0
                                and cres.get("plan_id")
                            ):
                                plan_by_id[str(cres["plan_id"])] = float(d_val)
                        elif cop == "execute":
                            cstate = cres.get("state")
                            pid_raw = cargs.get("plan")
                            if not c_err and pid_raw and cstate in ("queued", "done", "started", "running"):
                                pid = str(pid_raw)
                                wkey = str(cres.get("run_id") or pid)
                                executed_runs.append((pid, wkey))
                                last_wait_key = wkey
                                if cstate == "done":
                                    wait_final[wkey] = ("done", 1.0)
                            elif cstate in ("rejected", "refused"):
                                refused = True
                            else:
                                has_unproved_op = True
                        elif cop == "wait":
                            if c_err:
                                has_unproved_op = True
                            else:
                                wkey = str(cres.get("run_id") or cargs.get("run") or cres.get("plan_id") or last_wait_key)
                                prog_raw = cres.get("progress")
                                if prog_raw is None:
                                    prog_val: float | None = None
                                elif isinstance(prog_raw, bool) or not isinstance(prog_raw, (int, float, np.number)) or not math.isfinite(float(prog_raw)):
                                    has_unproved_op = True
                                    prog_val = None
                                else:
                                    prog_val = float(prog_raw)
                                wait_final[wkey] = (cres.get("state"), prog_val)
                        elif cop in ("grip", "fingers", "hold"):
                            # Real grip() omits duration_s; treat interval as unproved under legacy timing.
                            has_unproved_op = True
                        elif cop == "observe" and cres.get("observation_id"):
                            call_obs_id = str(cres["observation_id"])
                            call_obs_res = cres

                    row_obs_id = row.get("observation_id")
                    out_oid = call_obs_id or (str(row_obs_id) if row_obs_id else None)
                    if out_oid is not None:
                        is_new_obs = out_oid not in captured_obs_order
                        if is_new_obs:
                            captured_obs_order.append(out_oid)
                            captured_obs_events.append((seq_int, out_oid))
                        if req_ops.get(seq_int) == "execute" and (is_new_obs or call_obs_id == out_oid):
                            exec_out_obs[seq_int] = out_oid
                        cap_failed = bool(
                            row.get("vision_error")
                            or res_obj.get("vision_error")
                            or data_obj.get("vision_error")
                            or ("images" in row and not row.get("images"))
                            or ("images" in res_obj and not res_obj.get("images"))
                            or ("images" in data_obj and not data_obj.get("images"))
                            or (
                                call_obs_res is not None
                                and (
                                    call_obs_res.get("vision_error")
                                    or ("images" in call_obs_res and not call_obs_res.get("images"))
                                )
                            )
                        )
                        if is_new_obs and cap_failed:
                            failed_obs_ids.add(out_oid)
                        _load_session_obs_frame(out_oid)
                        if "obs_frame" in row:
                            rf = row["obs_frame"]
                            if not isinstance(rf, bool) and isinstance(rf, (int, np.integer)) and 0 <= int(rf) < n:
                                broker_obs_frames.setdefault(out_oid, int(rf))
                            else:
                                broker_obs_frames.setdefault(out_oid, None)
                        if "obs_time" in row:
                            rt = row["obs_time"]
                            if not isinstance(rt, bool) and isinstance(rt, (int, float, np.number)) and math.isfinite(float(rt)):
                                broker_obs_times.setdefault(out_oid, float(rt))
                            else:
                                broker_obs_times.setdefault(out_oid, None)

                    all_runs_done = bool(executed_runs) and all(
                        pid in plan_by_id
                        and wkey in wait_final
                        and wait_final[wkey][0] == "done"
                        and (wait_final[wkey][1] is None or wait_final[wkey][1] >= 0.999)
                        for pid, wkey in executed_runs
                    )
                    if not executed_runs and not has_unproved_op and (refused or not exec_moved[seq_int]):
                        exec_durs[seq_int] = 0.0
                    elif has_unproved_op:
                        exec_durs[seq_int] = None
                    elif all_runs_done:
                        exec_durs[seq_int] = sum(plan_by_id[pid] for pid, _wkey in executed_runs)
                    else:
                        exec_durs[seq_int] = None

    for _seq, obs_in, _req_body in exec_requests:
        if obs_in:
            _load_session_obs_frame(obs_in)

    has_session_frames = (session_obs_dir is not None) or bool(session_obs_frames)
    has_broker_frames = (not has_session_frames) and bool(broker_obs_frames or broker_obs_times)
    has_immutable_frames = has_session_frames or has_broker_frames
    obs_frames_map = None if has_immutable_frames else (meta.get("obs_frames") if isinstance(meta.get("obs_frames"), dict) else None)
    obs_times_map = None if has_immutable_frames else (meta.get("obs_times") if isinstance(meta.get("obs_times"), dict) else None)
    obs_alignment_available = has_immutable_frames or (obs_frames_map is not None) or (obs_times_map is not None)

    def _resolve_obs_orig_idx(oid: str | None) -> int | None:
        if not oid:
            return None
        if has_session_frames:
            return session_obs_frames.get(oid)
        if has_broker_frames:
            if oid in broker_obs_frames:
                return broker_obs_frames[oid]
            if oid in broker_obs_times and time_valid and not stalled_clock:
                tv = broker_obs_times[oid]
                if tv is None or tv < float(orig_time[0]) - 0.15 or tv > float(orig_time[-1]) + 0.15:
                    return None
                return int(np.clip(np.searchsorted(orig_time, tv, side="left"), 0, n - 1))
            return None
        if obs_frames_map is not None and oid in obs_frames_map:
            raw_i = obs_frames_map[oid]
            if isinstance(raw_i, bool) or not isinstance(raw_i, (int, np.integer)):
                return None
            iv = int(raw_i)
            return iv if 0 <= iv < n else None
        if obs_times_map is not None and oid in obs_times_map and time_valid and not stalled_clock:
            raw_t = obs_times_map[oid]
            if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float, np.number)):
                return None
            tv = float(raw_t)
            if not math.isfinite(tv) or tv < float(orig_time[0]) - 0.15 or tv > float(orig_time[-1]) + 0.15:
                return None
            return int(np.clip(np.searchsorted(orig_time, tv, side="left"), 0, n - 1))
        return None

    def _obs_is_visible(oid: str | None) -> bool:
        if not oid or oid in failed_obs_ids:
            return False
        oi = _resolve_obs_orig_idx(oid)
        return oi is not None and _vis_at_orig(oi)

    ordered_obs_ids: list[str] = list(captured_obs_order)
    for _seq, obs_in, _req_body in exec_requests:
        if obs_in and obs_in not in ordered_obs_ids:
            ordered_obs_ids.append(obs_in)

    # Require a valid visible captured observation whenever observation capture alignment is present.
    first_visible_idx: int | None = None
    first_visible_seq: int | None = None
    if obs_alignment_available:
        for seq_c, oid in captured_obs_events:
            if _obs_is_visible(oid):
                first_visible_seq = int(seq_c)
                break
        for oid in ordered_obs_ids:
            if _obs_is_visible(oid):
                oi = _resolve_obs_orig_idx(oid)
                assert oi is not None
                first_visible_idx = int(oi)
                break
    elif n_eff > 1:
        stride_20hz = max(1, int(round(FPS / 20)))
        scan_indices = sorted(set(list(range(stride_20hz, n_eff, stride_20hz)) + [n_eff - 1]))
        for idx in scan_indices:
            orig_i = int(keep_indices[idx])
            if _vis_at_orig(orig_i):
                first_visible_idx = orig_i
                break

    # Started out-of-FOV: enforce strict causal prefix discipline
    end_orig = int(first_visible_idx) if first_visible_idx is not None else (n - 1)
    if time_valid and not stalled_clock and n_eff >= 2:
        total_dur_s = max(0.0, float(t_eff[-1] - t_eff[0]))
        pre_lockon_s = max(0.0, float(orig_time[end_orig] - orig_time[0]))
    else:
        total_dur_s = 0.0
        pre_lockon_s = 0.0
    pre_lockon_ratio = (pre_lockon_s / total_dur_s) if (first_visible_idx is not None and total_dur_s > 1e-6) else 1.0

    causal_violations: list[str] = []

    def _add_violation(code: str) -> None:
        if code not in causal_violations:
            causal_violations.append(code)

    if conflicting_sweep_dir:
        _add_violation("v_causal:conflicting_sweep_dir")
    if not allow_sweep:
        _add_violation("v_causal:out_of_fov_disallowed")
    if first_visible_idx is None:
        _add_violation("v_causal:no_landmark_lockon")
    if stalled_clock or total_dur_s <= 1e-6:
        _add_violation("v_causal:stalled_or_nonmonotonic_clock")

    def _check_physics_span(q_span: np.ndarray) -> tuple[int, float, float]:
        obs_dir = 0
        net_dyaw = 0.0
        max_disp = 0.0
        if not _has_floating_base(model) or len(q_span) == 0:
            return obs_dir, net_dyaw, max_disp
        root_q, _ = _root_addresses(model)
        xy = q_span[:, root_q : root_q + 2]
        max_disp = float(np.max(np.linalg.norm(xy - xy[0], axis=1)))
        if max_disp > 0.25:
            _add_violation("v_causal:blind_translation_before_lockon")
        quats = q_span[:, root_q + 3 : root_q + 7]
        if len(quats) >= 2 and np.all(np.linalg.norm(quats, axis=1) > 1e-6):
            mats = Rotation.from_quat(quats, scalar_first=True).as_matrix()
            raw_yaw = np.arctan2(mats[:, 1, 0], mats[:, 0, 0])
            unwrapped_deg = np.degrees(np.unwrap(raw_yaw))
            dyaw_deg = unwrapped_deg - unwrapped_deg[0]
            net_dyaw = float(dyaw_deg[-1])
            cross = np.where(np.abs(dyaw_deg) >= 12.0)[0]
            if len(cross) > 0:
                obs_dir = 1 if float(dyaw_deg[int(cross[0])]) > 0.0 else -1
            signed = dyaw_deg * float(sweep_dir)
            running_peak = np.maximum.accumulate(signed)
            if float(np.min(signed - running_peak)) < -12.0:
                _add_violation("v_causal:physics_wrong_way_turn")
        return obs_dir, net_dyaw, max_disp

    observed_turn_dir, net_pre_lockon_dyaw_deg, max_xy_disp_m = _check_physics_span(qpos_log[: end_orig + 1])

    first_turn_deg: float | None = None
    first_walk_target: list[float] | None = None

    def _record_and_check_yaw(raw_deg: object) -> None:
        nonlocal first_turn_deg
        if raw_deg is None:
            return
        if isinstance(raw_deg, bool) or not isinstance(raw_deg, (int, float, np.number)):
            _add_violation("v_causal:privileged_turn_direction")
            return
        deg = float(raw_deg)
        if not math.isfinite(deg):
            _add_violation("v_causal:privileged_turn_direction")
            return
        if first_turn_deg is None and abs(deg) > 5.0:
            first_turn_deg = round(deg, 2)
        if abs(deg) > 1.0 and (deg * float(sweep_dir) < 0.0):
            _add_violation("v_causal:privileged_turn_direction")

    def _audit_blind_request(req_body: dict) -> None:
        nonlocal first_walk_target
        walk = req_body.get("walk")
        if isinstance(walk, dict):
            footsteps = walk.get("footsteps")
            if footsteps:
                _add_violation("v_causal:blind_footsteps_before_lockon")
                if isinstance(footsteps, (list, tuple)):
                    for fs in footsteps:
                        if isinstance(fs, dict):
                            _record_and_check_yaw(fs.get("root_yaw_deg"))
            _record_and_check_yaw(walk.get("turn_deg"))
            wt = walk.get("target")
            if wt is not None:
                if not isinstance(wt, (list, tuple)) or len(wt) < 2:
                    _add_violation("v_causal:blind_translation_before_lockon")
                else:
                    wx_r, wy_r = wt[0], wt[1]
                    if (
                        isinstance(wx_r, bool)
                        or isinstance(wy_r, bool)
                        or not isinstance(wx_r, (int, float, np.number))
                        or not isinstance(wy_r, (int, float, np.number))
                    ):
                        _add_violation("v_causal:blind_translation_before_lockon")
                    else:
                        wx, wy = float(wx_r), float(wy_r)
                        if not (math.isfinite(wx) and math.isfinite(wy)):
                            _add_violation("v_causal:blind_translation_before_lockon")
                        else:
                            if first_walk_target is None:
                                first_walk_target = [round(wx, 4), round(wy, 4)]
                            if math.hypot(wx, wy) > 1e-3:
                                _add_violation("v_causal:blind_translation_before_lockon")
        torso = req_body.get("torso")
        if isinstance(torso, dict):
            _record_and_check_yaw(torso.get("yaw_deg"))
            _record_and_check_yaw(torso.get("turn_deg"))

    request_alignment = "none"
    if obs_alignment_available and exec_requests:
        request_alignment = "camera_frame" if has_session_frames else "obs_frames"
        for req_i, (seq, obs_in, req_body) in enumerate(exec_requests):
            if first_visible_seq is not None and seq is not None and seq > first_visible_seq:
                # End blind-prefix audit once an earlier captured observation confirmed visibility.
                break
            obs_idx = _resolve_obs_orig_idx(obs_in)
            if obs_idx is None:
                request_alignment = "unknown"
                _add_violation("v_causal:unaligned_request_observation")
                _audit_blind_request(req_body)
                continue
            if _obs_is_visible(obs_in):
                break
            _audit_blind_request(req_body)
            out_oid = exec_out_obs.get(seq) if seq is not None else None
            if out_oid is not None:
                out_idx = _resolve_obs_orig_idx(out_oid)
                if out_idx is None or out_idx < obs_idx:
                    request_alignment = "unknown"
                    _add_violation("v_causal:unaligned_request_observation")
                    span_hi = n - 1
                else:
                    span_hi = out_idx
            elif has_immutable_frames and (seq is None or exec_moved.get(seq, True)):
                request_alignment = "unknown"
                _add_violation("v_causal:unaligned_request_observation")
                span_hi = n - 1
            else:
                next_idx = (
                    _resolve_obs_orig_idx(exec_requests[req_i + 1][1]) if (req_i + 1 < len(exec_requests)) else None
                )
                span_hi = next_idx if (next_idx is not None and next_idx >= obs_idx) else (n - 1)
            if span_hi > end_orig:
                _check_physics_span(qpos_log[obs_idx : span_hi + 1])
    elif exec_requests:
        request_alignment = "legacy_executed_plan_time"
        cum_sim_s = 0.0
        lockon_limit_s = pre_lockon_s if first_visible_idx is not None else float("inf")
        for req_i, (seq, _obs_in, req_body) in enumerate(exec_requests):
            if cum_sim_s < lockon_limit_s - 1e-6 or (req_i == 0 and cum_sim_s == 0.0):
                _audit_blind_request(req_body)
            else:
                break
            dur = exec_durs.get(seq) if seq is not None else None
            if dur is None:
                request_alignment = "unknown"
                _add_violation("v_causal:unaligned_request_observation")
                break
            cum_sim_s += dur

    if first_visible_idx is not None and total_dur_s > 1e-6 and pre_lockon_ratio > max_pre_lockon_ratio:
        _add_violation("v_causal:excessive_pre_lockon_ratio")

    sign_matches_oracle: bool | None = None
    if observed_turn_dir != 0 and abs(initial_bearing_deg) > 1e-6:
        sign_matches_oracle = bool(observed_turn_dir * initial_bearing_deg > 0.0)
    elif first_turn_deg is not None and abs(first_turn_deg) > 5.0 and abs(initial_bearing_deg) > 1e-6:
        sign_matches_oracle = bool(first_turn_deg * initial_bearing_deg > 0.0)

    v_causal = {
        "passed": len(causal_violations) == 0,
        "started_out_of_fov": True,
        "first_visible_idx": first_visible_idx,
        "pre_lockon_s": round(pre_lockon_s, 3),
        "pre_lockon_ratio": round(pre_lockon_ratio, 4),
        "sweep_dir": sweep_dir,
        "observed_turn_dir": int(observed_turn_dir),
        "net_pre_lockon_dyaw_deg": round(net_pre_lockon_dyaw_deg, 2),
        "max_pre_lockon_xy_disp_m": round(max_xy_disp_m, 4),
        "first_turn_deg": first_turn_deg,
        "first_walk_target": first_walk_target,
        "request_alignment": request_alignment,
        "sign_matches_oracle_bearing": sign_matches_oracle,
        "violations": causal_violations,
    }
    return v_semantic, v_causal


def verify(
    sim_dir: Path,
    *,
    episode_dir: Path | None = None,
    task_spec: TaskSpec | None = None,
    hand_name: str | None = None,
    camera_profile: str | None = None,
    run_robustness: bool = False,
) -> dict:
    """Run layered V0-V5 + V_vis verification on a completed simulator directory."""
    sim_dir = Path(sim_dir)
    scene_spec = json.loads((sim_dir / "scene_spec.json").read_text()) if (sim_dir / "scene_spec.json").is_file() else {}
    spec = task_spec or from_scene_spec(scene_spec)
    ep_meta = {}
    if episode_dir is not None and (Path(episode_dir) / "episode.json").is_file():
        ep_meta = json.loads((Path(episode_dir) / "episode.json").read_text())

    hand_id = hand_name or ep_meta.get("hand") or current_hand().name
    hand = HANDS.get(hand_id, current_hand())
    cam_id = camera_profile or ep_meta.get("camera")

    # V0: Integrity
    qpos_log, qvel_log, time, complete_coverage = physics_log(sim_dir)
    finite = bool(np.isfinite(qpos_log).all() and (qvel_log is None or np.isfinite(qvel_log).all()))
    max_qvel = float(np.abs(qvel_log).max()) if qvel_log is not None and len(qvel_log) else 0.0
    v0_passed = bool(complete_coverage and finite and len(qpos_log) >= 2 and max_qvel < 120.0)
    v0 = {
        "passed": v0_passed,
        "frames": int(len(qpos_log)),
        "duration_s": round(float(time[-1] - time[0]), 3) if len(time) > 1 else 0.0,
        "complete_coverage": bool(complete_coverage),
        "finite": finite,
        "max_abs_qvel": round(max_qvel, 2),
    }

    model_path = sim_dir / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    # V3: Hardware safety gate (using robot-centric root & body slices so native LocoManiLab logs stay accurate)
    robot_qpos, robot_qvel, root_q = _robot_safety_views(model, qpos_log, qvel_log)
    v3_raw = safety(robot_qpos, robot_qvel, time, model=None, complete_coverage=complete_coverage)
    v3 = {"passed": bool(v3_raw["safety_passed"]), **v3_raw}

    targets_path = sim_dir / "scene_targets.json"
    scene_targets = json.loads(targets_path.read_text()) if targets_path.is_file() else {}

    target_name = spec.objects.get("target", "")
    target_gid = _resolve_geom_from_targets(model, scene_targets, target_name)
    if target_gid is None:
        target_gid = _resolve_target_geom(model, target_name)

    dest_hint = str(spec.objects.get("destination_hint") or spec.objects.get("destination_geom") or "")
    dest_gid = _resolve_geom_from_targets(model, scene_targets, dest_hint) if dest_hint else None
    if dest_gid is None and dest_hint:
        dest_gid = _resolve_target_geom(model, dest_hint)
    if dest_gid is None and isinstance(spec.objects.get("destination"), dict):
        dname_spec = spec.objects["destination"].get("name") or spec.objects["destination"].get("geom")
        if dname_spec:
            dest_gid = _resolve_target_geom(model, str(dname_spec))

    distractor_gids = {
        dname: gid for dname in spec.objects.get("distractors", []) if (gid := _resolve_target_geom(model, dname)) is not None
    }

    # Pre-collect allowed effector geoms via embodiment-agnostic Hand.effector_geoms
    allowed_modes = spec.contact_policy.get("allowed_modes", ["finger_pad", "palm"])
    allowed_geoms: dict[str, list[int]] = {}
    for side in SIDES:
        gids: set[int] = set()
        for mode in allowed_modes:
            gids.update(hand.effector_geoms(model, side, mode))
        allowed_geoms[side] = sorted(gids)
    all_allowed = sorted({g for gs in allowed_geoms.values() for g in gs})

    n = len(qpos_log)
    # Kinematics replay across all frames for target, distractors, and contact proximity
    target_pos = np.zeros((n, 3))
    lowest_z = np.zeros(n)
    effector_dist = np.full(n, np.inf)
    distractor_start = {}
    distractor_max_shift = {k: 0.0 for k in distractor_gids}

    half_xyz = None
    if target_gid is not None:
        raw_half = spec.objects.get("item_half_xyz")
        half_xyz = np.asarray(raw_half, float) if raw_half is not None else np.asarray(model.geom_size[target_gid], float)
        if half_xyz.size == 1 or model.geom_type[target_gid] == mujoco.mjtGeom.mjGEOM_SPHERE:
            half_xyz = np.full(3, float(half_xyz[0]))
        elif model.geom_type[target_gid] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            half_xyz = np.array([float(half_xyz[0]), float(half_xyz[0]), float(half_xyz[1])])

    target_contact_gids: list[int] = []
    if target_gid is not None:
        target_contact_gids = resolve_target_geoms(
            model, target_gid, scene_targets, target_name, collision_only=True
        )

    t_rbound = np.asarray(model.geom_rbound[target_contact_gids], dtype=float) if target_contact_gids else np.zeros(0)
    e_rbound = np.asarray(model.geom_rbound[all_allowed], dtype=float) if all_allowed else np.zeros(0)
    pair_thresh = (t_rbound[:, None] + e_rbound[None, :] + 0.08) if (len(t_rbound) and len(e_rbound)) else None

    for i in range(n):
        data.qpos[:] = qpos_log[i]
        mujoco.mj_kinematics(model, data)
        if target_gid is not None:
            target_pos[i] = data.geom_xpos[target_gid]
            rot_z = np.abs(data.geom_xmat[target_gid].reshape(3, 3)[2])
            lowest_z[i] = target_pos[i, 2] - float(rot_z @ half_xyz)
            if all_allowed and pair_thresh is not None:
                # Exact bounding-sphere broadphase (triangle inequality): stride=1 whenever spheres could be within 8 cm
                t_c = data.geom_xpos[target_contact_gids]
                e_c = data.geom_xpos[all_allowed]
                cdist = np.linalg.norm(t_c[:, None, :] - e_c[None, :, :], axis=-1)
                if bool(np.any(cdist <= pair_thresh)):
                    effector_dist[i] = min(
                        mujoco.mj_geomDistance(model, data, tg, gid, 0.25, None)
                        for tg in target_contact_gids
                        for gid in all_allowed
                    )
        for dname, dgid in distractor_gids.items():
            pos = data.geom_xpos[dgid].copy()
            if i == 0:
                distractor_start[dname] = pos
            else:
                shift = float(np.linalg.norm(pos - distractor_start[dname]))
                if shift > distractor_max_shift[dname]:
                    distractor_max_shift[dname] = shift

    # V1: Goal State
    goal = spec.goal
    pred = goal.get("predicate", "lifted_hold")
    v1: dict = {"predicate": pred, "passed": False}
    bench_file = sim_dir / "benchmark_result.json"
    if bench_file.is_file():
        v1["native_benchmark"] = json.loads(bench_file.read_text())

    upright_final = bool(qpos_log[-1, root_q + 2] >= UPRIGHT)
    pelvis_z_series = qpos_log[:, root_q + 2]
    if pred == "native_benchmark":
        nb = v1.get("native_benchmark") or {}
        v1["passed"] = bool(nb.get("success") and nb.get("genuine", nb.get("success")))
        v1["upright"] = upright_final
    elif target_gid is not None:
        rise = target_pos[:, 2] - target_pos[0, 2]
        min_lift = float(goal.get("min_lift_m", LIFT))
        margin = float(goal.get("margin_m", MARGIN))
        v1.update(
            {
                "upright": upright_final,
                "maximum_lift_m": round(float(rise.max()), 4),
                "final_lift_m": round(float(rise[-1]), 4),
            }
        )
        if pred == "lifted_hold":
            support_z = spec.objects.get("support_z")
            if support_z is not None:
                clearance = lowest_z - float(support_z)
                held = (clearance >= min_lift) & (rise >= min_lift) & (pelvis_z_series >= UPRIGHT)
                v1["final_bottom_clearance_m"] = round(float(clearance[-1]), 4)
            else:
                held = (rise >= min_lift) & (pelvis_z_series >= UPRIGHT)
            hold_req = float(goal.get("hold_s", 0.2))
            v1["longest_hold_s"] = round(longest_hold(held, time), 3)
            v1["final_hold_s"] = round(trailing_hold(held, time), 3)
            v1["hold_seconds"] = hold_req
            v1["passed"] = bool(v1["final_hold_s"] >= hold_req and upright_final)
        elif pred in ("placed_in", "placed_on", "box_carry"):
            facts = spec.objects.get("destination") or {}
            item_h = float(spec.objects.get("item_height") or (2.0 * half_xyz[2]))
            centre = target_pos[-1]
            over_dest = over(facts, centre[:2]) if facts else False
            resting = facts.get("base_z", 0.0) + facts.get("floor_z", 0.0) + item_h / 2.0
            height_above = float(centre[2] - resting)
            v1["over_destination"] = over_dest
            v1["height_above_resting_m"] = round(height_above, 4)
            if pred == "placed_in":
                low = bool(centre[2] - item_h / 2.0 <= facts.get("base_z", 0.0) + facts.get("rim_z", 0.1))
                v1["below_rim"] = low
                v1["passed"] = bool(float(rise.max()) >= min_lift and over_dest and low and upright_final)
            elif pred == "placed_on":
                low = abs(height_above) <= margin
                v1["passed"] = bool(float(rise.max()) >= min_lift and over_dest and low and upright_final)
            else:  # box_carry
                low = abs(height_above) <= margin
                data.qpos[:] = qpos_log[-1]
                mujoco.mj_kinematics(model, data)
                clearances = {}
                for side in SIDES:
                    gs = hand.effector_geoms(model, side, "any")
                    if gs:
                        clearances[side] = round(
                            float(min(mujoco.mj_geomDistance(model, data, target_gid, g, 1.0, None) for g in gs)), 4
                        )
                min_clear = float(goal.get("min_hand_clearance_m", 0.03))
                hands_clear = bool(len(clearances) == 2 and min(clearances.values()) >= min_clear)
                v1["final_hand_clearance_m"] = clearances
                v1["hands_clear"] = hands_clear
                v1["passed"] = bool(float(rise.max()) >= min_lift and over_dest and low and hands_clear and upright_final)

    # V2: Causal Process & Anti-Hacking
    cp = spec.contact_policy
    contact_dist = float(cp.get("contact_dist_m", 0.02))
    min_contact_s = float(cp.get("min_contact_s", 0.10))
    max_speed_lim = float(cp.get("max_object_speed_m_s", 2.0))
    max_dist_lim = float(cp.get("max_distractor_shift_m", 0.06))

    verified_segments = []
    causal_contact_start_idx: int | None = None
    if target_gid is not None and n >= 2:
        dt = np.maximum(np.diff(time), 1e-4)
        obj_speed = np.linalg.norm(np.diff(target_pos, axis=0), axis=1) / dt
        max_obj_speed = float(obj_speed.max()) if len(obj_speed) else 0.0
        in_contact = effector_dist <= contact_dist
        rise = target_pos[:, 2] - target_pos[0, 2]
        disp_3d = np.linalg.norm(target_pos - target_pos[0], axis=1)
        is_articulated = pred in ("articulated_open", "native_benchmark")
        active_obj_motion = (disp_3d >= 0.02) if is_articulated else (rise >= float(goal.get("min_lift_m", LIFT)))
        contact_during_motion = in_contact & ((disp_3d >= 0.01) | np.r_[False, obj_speed > 0.03])
        contact_s = float(np.sum(in_contact)) / FPS
        causal_contact_s = float(np.sum(contact_during_motion)) / FPS
        # Require sustained allowed contact overlapping the relevant task motion (prevents unaided lifts & supports drawers)
        motion_had_sustained_contact = False
        if np.any(active_obj_motion):
            first_m = int(np.argmax(active_obj_motion))
            win_lo = max(0, first_m - int(0.4 * FPS))
            win_hi = min(n, first_m + int(0.6 * FPS))
            win_contact_s = float(np.sum(in_contact[win_lo:win_hi])) / FPS
            motion_had_sustained_contact = bool(
                win_contact_s >= min(min_contact_s, 0.08) and causal_contact_s >= min_contact_s
            )
            # Anchor causal contact start to the contact run actively supporting task motion at/after first_m
            # (never an earlier disconnected touch inside [win_lo, first_m)).
            post_hits = np.where(in_contact[first_m:win_hi])[0]
            if len(post_hits) > 0:
                c_idx = int(first_m + post_hits[0])
            else:
                pre_hits = np.where(in_contact[win_lo:first_m])[0]
                last_pre = int(win_lo + pre_hits[-1]) if len(pre_hits) > 0 else -1
                # Only bridge an immediate <= 2-frame (0.04 s) contact gap right into first_m
                c_idx = last_pre if (last_pre >= 0 and (first_m - last_pre) <= 2) else -1
            if c_idx >= 0:
                while c_idx > 0 and bool(in_contact[c_idx - 1]):
                    c_idx -= 1
                causal_contact_start_idx = c_idx
            if motion_had_sustained_contact:
                verified_segments.append({"kind": "manipulation", "start_frame": win_lo, "end_frame": win_hi})
        worst_distractor = max(distractor_max_shift.values(), default=0.0)
        v2_passed = bool(
            motion_had_sustained_contact
            and causal_contact_s >= min_contact_s
            and max_obj_speed <= max_speed_lim
            and worst_distractor <= max_dist_lim
        )
        v2 = {
            "passed": v2_passed,
            "allowed_modes": allowed_modes,
            "effector_contact_s": round(contact_s, 3),
            "causal_contact_s": round(causal_contact_s, 3),
            "lift_had_allowed_contact": motion_had_sustained_contact,
            "max_object_speed_m_s": round(max_obj_speed, 3),
            "max_distractor_shift_m": round(worst_distractor, 4),
            "distractor_shifts_m": {k: round(v, 4) for k, v in distractor_max_shift.items()},
        }
    else:
        v2 = {
            "passed": bool(v1["passed"]),
            "note": "target geom unresolved in scene.xml; deferred to V1",
            "allowed_modes": allowed_modes,
        }

    # V_vis: Staged Continuous Visual Observability & Camera Alignment Gate (fail-closed)
    is_articulated_task = bool(goal.get("is_articulated", False)) or pred == "articulated_open"
    requires_place_vis = bool(pred in ("placed_in", "placed_on", "box_carry") or dest_hint)
    if target_gid is not None:
        disp_3d = np.linalg.norm(target_pos - target_pos[0], axis=1)
        if is_articulated_task:
            onset_hits = np.where(disp_3d >= 0.015)[0]
        else:
            onset_hits = np.where((target_pos[:, 2] - target_pos[0, 2]) >= 0.015)[0]
        contact_hits = np.where(effector_dist <= contact_dist)[0]
        # Anchor pre-grasp visibility to the causal contact run responsible for object motion
        # so an incidental early touch cannot certify a later blind manipulation.
        if causal_contact_start_idx is not None:
            initial_contact = bool(causal_contact_start_idx == 0)
            onset_candidates = [int(causal_contact_start_idx)]
            if len(onset_hits):
                onset_candidates.append(int(onset_hits[0]))
            onset = min(onset_candidates)
        else:
            # No contiguous contact run overlapped task motion: anchor to motion onset itself (if any)
            # so a disconnected earlier touch cannot certify a later blind motion.
            if len(onset_hits):
                onset = int(onset_hits[0])
                initial_contact = bool(onset == 0)
            elif len(contact_hits):
                onset = int(contact_hits[0])
                initial_contact = bool(onset == 0)
            else:
                onset = n - 1
                initial_contact = False

        stride_20hz = max(1, int(round(FPS / 20)))
        last_k = max(1, int(spec.visibility_policy.get("last_k_frames", 5)))
        target_geom_set = set(resolve_target_geoms(model, target_gid, scene_targets, target_name))
        if initial_contact:
            pre_grasp_vis = {
                "passed": False,
                "reason": "initial_contact_at_frame_zero",
                "camera_profile": cam_id or "d455",
                "max_visible_px": 0.0,
                "valid_depth_ratio": 0.0,
                "unoccluded_ratio": 0.0,
                "visible_frame_ratio": 0.0,
                "last_k_visible": False,
                "last_k_checked": 0,
                "samples_checked": 0,
                "in_fov_frames": 0,
                "best_frame": -1,
            }
        else:
            # Pre-grasp / approach window: last 2.5 s by recorded simulation timestamp leading into causal onset
            pre_end = max(0, onset - 1) if onset > 0 else 0
            t_cut = float(time[pre_end]) - 2.5
            win_start = int(np.searchsorted(time[: pre_end + 1], t_cut, side="left"))
            tail_frames = list(range(max(win_start, pre_end - last_k + 1), pre_end + 1))
            pre_samples = sorted(set(list(range(win_start, pre_end + 1, stride_20hz)) + tail_frames))
            pre_grasp_vis = _evaluate_visibility_stage(
                model,
                data,
                qpos_log,
                target_gid,
                pre_samples,
                cam_id,
                spec.visibility_policy,
                target_geom_set=target_geom_set,
                min_ratio_key="min_approach_visible_ratio",
                default_min_ratio=0.80,
                last_k_key="last_k_frames",
                default_last_k=5,
                allow_search_prefix=True,
                min_lockon_s=float(spec.visibility_policy.get("min_lockon_s", 0.8)),
                fps=float(FPS),
                times=time,
            )

        stages_vis: dict[str, dict] = {"pre_grasp": pre_grasp_vis}
        v_vis_passed = bool(pre_grasp_vis["passed"])

        # Pre-place / destination visibility check: fail-closed when placement is required!
        if requires_place_vis or dest_gid is not None:
            if dest_gid is None or n <= onset + 2:
                pre_place_vis = {
                    "passed": False,
                    "reason": "destination_unresolved_or_no_post_onset_window",
                    "camera_profile": cam_id or "d455",
                    "max_visible_px": 0.0,
                    "valid_depth_ratio": 0.0,
                    "unoccluded_ratio": 0.0,
                    "visible_frame_ratio": 0.0,
                    "last_k_visible": False,
                    "last_k_checked": 0,
                    "samples_checked": 0,
                    "in_fov_frames": 0,
                    "best_frame": -1,
                }
            else:
                dest_geom_set = set(resolve_target_geoms(model, dest_gid, scene_targets, dest_hint))
                release_idx = int(contact_hits[-1]) if len(contact_hits) and int(contact_hits[-1]) > onset else (n - 1)
                dest_lo = max(onset, release_idx - int(2.5 * FPS))
                dest_last_k = max(1, int(spec.visibility_policy.get("destination_last_k_frames", 3)))
                dest_tail = list(range(max(dest_lo, release_idx - dest_last_k + 1), release_idx + 1))
                dest_samples = sorted(set(list(range(dest_lo, release_idx + 1, stride_20hz)) + dest_tail))
                pre_place_vis = _evaluate_visibility_stage(
                    model,
                    data,
                    qpos_log,
                    dest_gid,
                    dest_samples,
                    cam_id,
                    spec.visibility_policy,
                    target_geom_set=dest_geom_set,
                    min_ratio_key="destination_min_visible_ratio",
                    default_min_ratio=0.60,
                    last_k_key="destination_last_k_frames",
                    default_last_k=3,
                )
            stages_vis["pre_place"] = pre_place_vis
            v_vis_passed = bool(v_vis_passed and pre_place_vis["passed"])

        # Multi-object ordered_targets check (e.g. can -> basket, then boxed_food -> basket)
        ordered_pairs = spec.objects.get("ordered_targets") or []
        if ordered_pairs and len(ordered_pairs) > 1:
            sub_results = {}
            for pair_idx, pair in enumerate(ordered_pairs[1:], start=2):
                obj_r, dst_r = str(pair[0]), str(pair[1])
                og = _resolve_geom_from_targets(model, scene_targets, obj_r) or _resolve_target_geom(model, obj_r)
                dg = _resolve_geom_from_targets(model, scene_targets, dst_r) or _resolve_target_geom(model, dst_r)
                if og is None or dg is None:
                    sub_results[f"pair_{pair_idx}:{obj_r}->{dst_r}"] = {"passed": False, "reason": "unresolved_pair_geom"}
                    v_vis_passed = False
                    v2["passed"] = False
                    continue
                og_c = resolve_target_geoms(model, og, scene_targets, obj_r, collision_only=True)
                o_pos = np.zeros((n, 3))
                o_dist = np.full(n, np.inf)
                og_rbound = np.asarray(model.geom_rbound[og_c], dtype=float)
                o_pair_thresh = (og_rbound[:, None] + e_rbound[None, :] + 0.08) if len(e_rbound) else None
                for i in range(n):
                    data.qpos[:] = qpos_log[i]
                    mujoco.mj_kinematics(model, data)
                    o_pos[i] = data.geom_xpos[og]
                    if all_allowed and o_pair_thresh is not None:
                        oc = data.geom_xpos[og_c]
                        ec = data.geom_xpos[all_allowed]
                        cdist = np.linalg.norm(oc[:, None, :] - ec[None, :, :], axis=-1)
                        if bool(np.any(cdist <= o_pair_thresh)):
                            o_dist[i] = min(mujoco.mj_geomDistance(model, data, tg, g, 0.25, None) for tg in og_c for g in all_allowed)
                o_in_contact = o_dist <= contact_dist
                o_disp = np.linalg.norm(o_pos - o_pos[0], axis=1)
                o_dt = np.maximum(np.diff(time), 1e-4)
                o_spd = np.linalg.norm(np.diff(o_pos, axis=0), axis=1) / o_dt
                o_moving = np.r_[False, o_spd > 0.03]
                o_causal = o_in_contact & o_moving
                o_moved = o_disp >= 0.02
                o_contact_ok = False
                if np.any(o_moved):
                    fm = int(np.argmax(o_moved))
                    w_lo, w_hi = max(0, fm - int(0.4 * FPS)), min(n, fm + int(0.6 * FPS))
                    w_s = float(np.sum(o_causal[w_lo:w_hi])) / FPS
                    o_contact_ok = bool(w_s >= min(min_contact_s, 0.08) and float(np.sum(o_causal)) / FPS >= min_contact_s)
                o_hits = np.where(o_in_contact)[0]
                o_onset = int(o_hits[0]) if len(o_hits) > 0 else (n - 1)
                if len(o_hits) == 0 or o_onset == 0:
                    o_vis = {"passed": False, "reason": "no_pre_contact_window"}
                    d_vis = {"passed": False, "reason": "no_release_window"}
                else:
                    pe = max(0, o_onset - 1)
                    ws = max(0, pe - int(2.5 * FPS))
                    tf = list(range(max(ws, pe - last_k + 1), pe + 1))
                    ps = sorted(set(list(range(ws, pe + 1, stride_20hz)) + tf))
                    o_vis = _evaluate_visibility_stage(
                        model, data, qpos_log, og, ps, cam_id, spec.visibility_policy,
                        target_geom_set=set(resolve_target_geoms(model, og, scene_targets, obj_r)),
                    )
                    rel_i = int(o_hits[-1])
                    dl = max(o_onset, rel_i - int(2.5 * FPS))
                    dk = max(1, int(spec.visibility_policy.get("destination_last_k_frames", 3)))
                    dtail = list(range(max(dl, rel_i - dk + 1), rel_i + 1))
                    dsamp = sorted(set(list(range(dl, rel_i + 1, stride_20hz)) + dtail))
                    d_vis = _evaluate_visibility_stage(
                        model, data, qpos_log, dg, dsamp, cam_id, spec.visibility_policy,
                        target_geom_set=set(resolve_target_geoms(model, dg, scene_targets, dst_r)),
                        min_ratio_key="destination_min_visible_ratio", default_min_ratio=0.60,
                        last_k_key="destination_last_k_frames", default_last_k=3,
                    )
                pair_ok = bool(o_contact_ok and o_vis["passed"] and d_vis["passed"])
                sub_results[f"pair_{pair_idx}:{obj_r}->{dst_r}"] = {
                    "passed": pair_ok, "contact_ok": o_contact_ok, "pre_grasp": o_vis, "pre_place": d_vis,
                }
                if not o_contact_ok:
                    v2["passed"] = False
                if not (o_vis["passed"] and d_vis["passed"]):
                    v_vis_passed = False
            stages_vis["ordered_targets"] = sub_results

        v_vis = {
            **pre_grasp_vis,
            "passed": v_vis_passed,
            "stages": stages_vis,
        }
    else:
        v_vis = {
            "passed": False,
            "unresolved_target": True,
            "note": "target geom unresolved in scene.xml (fail-closed)",
            "stages": {},
        }
        target_geom_set = None

    # V_semantic & V_causal_prefix: initial instruction-pose compliance & causal blind-prefix discipline
    v_semantic, v_causal_prefix = evaluate_semantic_and_causal_prefix(
        model,
        data,
        qpos_log,
        time,
        target_gid,
        target_geom_set,
        cam_id,
        spec,
        episode_dir=episode_dir,
        ep_meta=ep_meta,
        sim_dir=sim_dir,
    )

    # Provenance (4-field contract, fail-closed for Track 2 RUA SFT)
    provenance = _inspect_provenance(episode_dir, ep_meta)
    perception_mode = provenance["perception_mode"]

    # V_pace: Motion smoothness & stall pacing gate
    v_pace = _evaluate_pacing(
        robot_qpos,
        robot_qvel,
        time,
        spec.pacing_policy,
        execution_mode=provenance["execution_mode"],
    )

    # V4: Language & Subgoal Alignment
    self_report = ep_meta.get("self_report")
    claimed_success = self_report.get("success") if isinstance(self_report, dict) else None
    premature_claim = bool(claimed_success is True and not v1["passed"])
    distractor_ok = float(v2.get("max_distractor_shift_m", 0.0)) <= max_dist_lim
    v4 = {
        "passed": bool((not premature_claim) and distractor_ok),
        "claimed_success": claimed_success,
        "premature_success_claim": premature_claim,
        "distractor_clean": distractor_ok,
    }

    # V5: Real2Sim physical parameter perturbation robustness (on-demand)
    if run_robustness and target_gid is not None:
        v5 = _evaluate_robustness(sim_dir, model_path, qpos_log, qvel_log, target_gid, hand, spec.robustness)
    else:
        v5 = {"passed": True, "skipped": True, "robust_pass_rate": None}

    failures = []
    if not v0["passed"]:
        failures.append("v0:integrity_failed")
    if not v1["passed"]:
        failures.append(f"v1:goal_{pred}_failed")
    if not v2["passed"]:
        if not v2.get("lift_had_allowed_contact", True):
            failures.append("v2:no_allowed_effector_contact")
        if v2.get("max_object_speed_m_s", 0.0) > max_speed_lim:
            failures.append("v2:object_speed_exceeded")
        if v2.get("max_distractor_shift_m", 0.0) > max_dist_lim:
            failures.append("v2:distractor_disturbed")
        if not any(f.startswith("v2:") for f in failures):
            failures.append("v2:causal_process_failed")
    if not v3["passed"]:
        failures.append("v3:safety_gate_failed")
    if not v4["passed"]:
        if premature_claim:
            failures.append("v4:premature_success_claim")
        if not distractor_ok:
            failures.append("v4:distractor_penalty")
    if not v_vis["passed"]:
        if v_vis.get("unresolved_target"):
            failures.append("v_vis:target_geom_unresolved")
        elif "pre_place" in (v_vis.get("stages") or {}) and not v_vis["stages"]["pre_place"]["passed"]:
            failures.append("v_vis:destination_not_visible_before_place")
        else:
            failures.append("v_vis:target_not_visible_in_ego_camera")
    if not v_pace["passed"]:
        failures.append("v_pace:pacing_or_smoothness_failed")
    if not v_semantic["passed"]:
        for code in v_semantic.get("violations") or ["v_semantic:failed"]:
            if code not in failures:
                failures.append(code)
    if not v_causal_prefix["passed"]:
        for code in v_causal_prefix.get("violations") or ["v_causal:failed"]:
            if code not in failures:
                failures.append(code)
    if not v5["passed"]:
        failures.append("v5:robustness_failed")

    passed_vla_pre_causal = bool(
        v0["passed"]
        and v1["passed"]
        and v2["passed"]
        and v3["passed"]
        and v_vis["passed"]
        and v_pace["passed"]
        and v5["passed"]
    )
    passed_vla = bool(passed_vla_pre_causal and v_semantic["passed"] and v_causal_prefix["passed"])
    passed_rua_sft = bool(
        passed_vla
        and v4["passed"]
        and perception_mode == "visual_only"
        and provenance["all_turns_public_mcp"]
    )
    eligible_dpo_negative = bool(
        v0["passed"]
        and v_vis["passed"]
        and perception_mode == "visual_only"
        and provenance["all_turns_public_mcp"]
        and (not passed_rua_sft)
    )

    return {
        "schema_version": 2,
        "task_id": spec.task_id,
        "lmc": spec.lmc,
        "hand": hand.name,
        "camera_profile": cam_id or "d455",
        "perception_mode": perception_mode,
        "provenance": provenance,
        "v0_integrity": v0,
        "v1_goal": v1,
        "v2_process": v2,
        "v3_safety": v3,
        "v4_language": v4,
        "v5_robustness": v5,
        "v_vis": v_vis,
        "v_pace": v_pace,
        "v_semantic": v_semantic,
        "v_causal_prefix": v_causal_prefix,
        "passed_vla_pre_causal": passed_vla_pre_causal,
        "passed_vla": passed_vla,
        "passed_rua_sft": passed_rua_sft,
        "eligible_dpo_negative": eligible_dpo_negative,
        "verified_segments": verified_segments,
        "failure_reasons": failures,
    }
