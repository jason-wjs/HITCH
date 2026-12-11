"""Causal-Aware Domain Randomization: landmark visibility, collision-free stratified sampling, mirror balancing, and DR metrics."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from wbc.eval.spec import LOCOMANILAB_CONTRACTS, TaskSpec
from wbc.eval.verifier import (
    _camera_params,
    _geom_half_extents,
    _root_addresses,
    _subtree_bodies,
    resolve_target_geoms,
)


def _floating_base_qadr(model: mujoco.MjModel) -> int:
    for name in ("robot0_floating_base_joint", "floating_base_joint"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            return int(model.jnt_qposadr[jid])
    root_q, _ = _root_addresses(model)
    return int(root_q)


_SUPPORT_FP_RADIUS = 0.38
_SUPPORT_Z_LO = 0.05
_SUPPORT_EPS = 1e-4


def parse_strict_sweep_dir(raw: object, *, allow_none: bool = True, label: str = "sweep_dir") -> int | None:
    """Validate ``sweep_dir`` is strictly an integer ``-1`` or ``1`` (rejecting booleans and floats)."""
    if raw is None:
        if allow_none:
            return None
        raise ValueError(f"{label} must be -1 or 1, got None")
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        raise ValueError(f"{label} must be integer -1 or 1, got {raw!r}")
    val = int(raw)
    if val not in (-1, 1):
        raise ValueError(f"{label} must be -1 or 1, got {raw!r}")
    return val


def _owning_free_joint_body(model: mujoco.MjModel, bid: int) -> int:
    cur = int(bid)
    while cur > 0:
        jnum = int(model.body_jntnum[cur])
        jadr = int(model.body_jntadr[cur])
        for k in range(jnum):
            if int(model.jnt_type[jadr + k]) == int(mujoco.mjtJoint.mjJNT_FREE):
                return cur
        cur = int(model.body_parentid[cur])
    return -1


def _robot_body_ids(model: mujoco.MjModel) -> set[int]:
    for jname in ("robot0_floating_base_joint", "floating_base_joint"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0 and int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
            bid = int(model.jnt_bodyid[jid])
            if bid > 0:
                return _subtree_bodies(model, bid)
    for name in ("pelvis", "robot0_pelvis"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            root_bid = _owning_free_joint_body(model, int(bid))
            if root_bid > 0:
                return _subtree_bodies(model, root_bid)
    return set()


def _torso_body_id(model: mujoco.MjModel) -> int:
    for name in ("torso_link", "robot0_torso_link"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            return int(bid)
    return -1


def _has_free_joint(model: mujoco.MjModel, bid: int) -> bool:
    cur = int(bid)
    while cur > 0:
        jnum = int(model.body_jntnum[cur])
        jadr = int(model.body_jntadr[cur])
        for k in range(jnum):
            if int(model.jnt_type[jadr + k]) == int(mujoco.mjtJoint.mjJNT_FREE):
                return True
        cur = int(model.body_parentid[cur])
    return False


def apply_local_spawn_offset(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_qpos: np.ndarray,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    yaw_deg: float = 0.0,
) -> None:
    """Reset ``data.qpos`` to ``base_qpos`` with local horizontal XY + z-yaw offset matching ``NativeTask``."""
    data.qpos[:] = base_qpos
    dx_f, dy_f, yaw_f = float(dx), float(dy), float(yaw_deg)
    if dx_f != 0.0 or dy_f != 0.0 or yaw_f != 0.0:
        root_qadr = _floating_base_qadr(model)
        q_orig = data.qpos[root_qadr + 3 : root_qadr + 7].copy()
        r_orig = Rotation.from_quat(q_orig, scalar_first=True)
        if dx_f != 0.0 or dy_f != 0.0:
            fwd = r_orig.as_matrix()[:, 0]
            yaw0 = float(np.arctan2(fwd[1], fwd[0]))
            c, s = math.cos(yaw0), math.sin(yaw0)
            data.qpos[root_qadr] += c * dx_f - s * dy_f
            data.qpos[root_qadr + 1] += s * dx_f + c * dy_f
        if yaw_f != 0.0:
            rot = Rotation.from_euler("z", yaw_f, degrees=True) * r_orig
            data.qpos[root_qadr + 3 : root_qadr + 7] = rot.as_quat(scalar_first=True)
    mujoco.mj_forward(model, data)


def support_column_geoms(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_pos: np.ndarray,
    exclude_gids: Iterable[int] = (),
) -> set[int]:
    """Find static non-robot, non-floor collision geoms supporting the column beneath ``target_pos``."""
    tpos = np.asarray(target_pos, dtype=float)
    robot_bodies = _robot_body_ids(model)
    excluded = {int(g) for g in exclude_gids}
    found: set[int] = set()
    for gid in range(model.ngeom):
        if gid in excluded:
            continue
        if not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
            continue
        bid = int(model.geom_bodyid[gid])
        if bid in robot_bodies:
            continue
        if _has_free_joint(model, bid):
            continue
        gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
        bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
        if "floor" in gname or "ground" in gname or "floor" in bname or "ground" in bname:
            continue
        half = _geom_half_extents(model, gid)
        rot = data.geom_xmat[gid].reshape(3, 3)
        pos = data.geom_xpos[gid]
        local_p = rot.T @ (tpos - pos)
        closest_world = pos + rot @ np.clip(local_p, -half, half)
        dxy = math.hypot(float(closest_world[0] - tpos[0]), float(closest_world[1] - tpos[1]))
        cz = float(closest_world[2])
        if dxy <= 0.35 and 0.05 <= cz <= float(tpos[2]):
            found.add(int(gid))
    return found


def _support_surface_points(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    col_gids: Iterable[int],
    target_pos: np.ndarray,
    *,
    fp_radius: float = _SUPPORT_FP_RADIUS,
) -> np.ndarray:
    """Sample actual outer OBB surface points of ``col_gids`` clipped inside the vertical column beneath ``target_pos``."""
    tx, ty, tz = float(target_pos[0]), float(target_pos[1]), float(target_pos[2])
    z_lo = _SUPPORT_Z_LO
    z_hi = max(z_lo, tz)
    fp_corners = np.array(
        [
            [tx + sx * fp_radius, ty + sy * fp_radius, zc]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for zc in (z_lo, z_hi)
        ],
        dtype=float,
    )
    collected: list[np.ndarray] = []
    for gid in sorted(col_gids):
        half = _geom_half_extents(model, int(gid))
        rot = data.geom_xmat[int(gid)].reshape(3, 3)
        pos = data.geom_xpos[int(gid)]
        local_fp = (fp_corners - pos) @ rot
        lo = np.maximum(-half, local_fp.min(axis=0))
        hi = np.minimum(half, local_fp.max(axis=0))
        if np.any(lo > hi + 1e-6):
            continue
        for ax in (0, 1, 2):
            a1, a2 = (i for i in (0, 1, 2) if i != ax)
            u_vals = np.linspace(lo[a1], hi[a1], 4) if (hi[a1] - lo[a1]) > 1e-4 else np.array([0.5 * (lo[a1] + hi[a1])])
            v_vals = np.linspace(lo[a2], hi[a2], 4) if (hi[a2] - lo[a2]) > 1e-4 else np.array([0.5 * (lo[a2] + hi[a2])])
            for side in (-1.0, 1.0):
                face_c = side * float(half[ax])
                if not (lo[ax] - 1e-5 <= face_c <= hi[ax] + 1e-5):
                    continue
                for u in u_vals:
                    for v in v_vals:
                        lp = np.zeros(3, dtype=float)
                        lp[ax] = face_c
                        lp[a1] = float(u)
                        lp[a2] = float(v)
                        wp = pos + rot @ lp
                        if (
                            math.hypot(float(wp[0]) - tx, float(wp[1]) - ty) <= fp_radius + _SUPPORT_EPS
                            and (z_lo - _SUPPORT_EPS) <= float(wp[2]) <= (z_hi + _SUPPORT_EPS)
                        ):
                            collected.append(wp)
    return np.vstack(collected) if collected else np.zeros((0, 3), dtype=float)


def _obb_sample_points_for_geom(model: mujoco.MjModel, data: mujoco.MjData, gid: int) -> tuple[np.ndarray, float]:
    half = _geom_half_extents(model, gid)
    local_pts = np.array(
        [[sx * half[0], sy * half[1], sz * half[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        + [
            [half[0], 0.0, 0.0],
            [-half[0], 0.0, 0.0],
            [0.0, half[1], 0.0],
            [0.0, -half[1], 0.0],
            [0.0, 0.0, half[2]],
            [0.0, 0.0, -half[2]],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    g_rot = data.geom_xmat[gid].reshape(3, 3)
    g_pos = data.geom_xpos[gid]
    return (local_pts @ g_rot.T) + g_pos, float(np.mean(half))


def check_landmark_visibility(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_gid: int,
    target_geom_set: set[int] | Sequence[int] | None,
    camera_profile: str | None,
    *,
    mode: str = "target",
    min_px: float = 40.0,
    central_margin: float = 0.02,
    min_depth_ratio: float = 0.25,
    col_gids_cache: set[int] | None = None,
) -> dict:
    """Evaluate ego-camera landmark visibility and torso-frame horizontal bearing at the current ``data`` pose."""
    if mode not in ("target", "support_footprint"):
        raise ValueError(f"unsupported approach_landmark mode: {mode!r}")

    torso_id = _torso_body_id(model)
    valid_target_gids = (
        {int(g) for g in target_geom_set}
        if target_geom_set
        else set(resolve_target_geoms(model, int(target_gid)))
    )
    if valid_target_gids:
        target_pos = np.mean([data.geom_xpos[g] for g in sorted(valid_target_gids)], axis=0)
    else:
        target_pos = data.geom_xpos[int(target_gid)].copy()

    if torso_id < 0:
        return {
            "visible": False,
            "mode": mode,
            "bearing_deg": 0.0,
            "dist_xy_m": 0.0,
            "unocc_pts": 0,
            "est_px": 0.0,
            "valid_depth_ratio": 0.0,
        }

    t_mat = data.xmat[torso_id].reshape(3, 3)
    t_pos = data.xpos[torso_id]
    fwd_xy = t_mat[:2, 0].copy()
    fnorm = float(np.linalg.norm(fwd_xy))
    if fnorm > 1e-6:
        fwd_xy /= fnorm
    else:
        fwd_xy = np.array([1.0, 0.0], dtype=float)
    left_xy = np.array([-fwd_xy[1], fwd_xy[0]], dtype=float)
    dxy_world = target_pos[:2] - t_pos[:2]
    rel_x = float(np.dot(dxy_world, fwd_xy))
    rel_y = float(np.dot(dxy_world, left_xy))
    bearing_deg = math.degrees(math.atan2(rel_y, rel_x))
    dist_xy_m = float(math.hypot(rel_x, rel_y))

    torso_to_opt, fx, fy, width, height, min_depth = _camera_params(model, camera_profile)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    t_world = np.eye(4)
    t_world[:3, :3] = t_mat
    t_world[:3, 3] = t_pos
    cam_world = t_world @ torso_to_opt
    cam_origin = cam_world[:3, 3].copy()
    world_to_cam = np.linalg.inv(cam_world)

    if mode == "target":
        sample_gids = sorted(valid_target_gids) if valid_target_gids else [int(target_gid)]
        chunks = []
        mean_halves = []
        for g in sample_gids:
            pts_g, mh = _obb_sample_points_for_geom(model, data, g)
            chunks.append(pts_g)
            mean_halves.append(mh)
        pts_world = np.vstack(chunks)
        mean_half = float(np.mean(mean_halves))
        allow_gids = valid_target_gids
        ray_tol = 0.08
        min_pts_req = 1
        eff_min_px = float(min_px)
    else:
        col_gids = (
            set(col_gids_cache)
            if col_gids_cache is not None
            else support_column_geoms(model, data, target_pos, exclude_gids=valid_target_gids)
        )
        if not col_gids:
            return {
                "visible": False,
                "mode": mode,
                "bearing_deg": round(float(bearing_deg), 2),
                "dist_xy_m": round(float(dist_xy_m), 3),
                "unocc_pts": 0,
                "est_px": 0.0,
                "valid_depth_ratio": 0.0,
            }
        fp_radius = _SUPPORT_FP_RADIUS
        pts_world = _support_surface_points(model, data, col_gids, target_pos, fp_radius=fp_radius)
        if len(pts_world) == 0:
            return {
                "visible": False,
                "mode": mode,
                "bearing_deg": round(float(bearing_deg), 2),
                "dist_xy_m": round(float(dist_xy_m), 3),
                "unocc_pts": 0,
                "est_px": 0.0,
                "valid_depth_ratio": 0.0,
            }
        mean_half = 0.02
        allow_gids = col_gids
        ray_tol = 0.06
        min_pts_req = 4
        eff_min_px = max(float(min_px), 400.0)

    pts_cam = (pts_world @ world_to_cam[:3, :3].T) + world_to_cam[:3, 3]
    zs = pts_cam[:, 2]
    valid = (zs >= min_depth) & (zs <= 4.5)
    valid_depth_ratio = float(np.mean(valid))
    if not np.any(valid):
        return {
            "visible": False,
            "mode": mode,
            "bearing_deg": round(float(bearing_deg), 2),
            "dist_xy_m": round(float(dist_xy_m), 3),
            "unocc_pts": 0,
            "est_px": 0.0,
            "valid_depth_ratio": round(valid_depth_ratio, 3),
        }

    us = fx * (pts_cam[:, 0] / np.where(valid, zs, 1.0)) + cx
    vs = fy * (pts_cam[:, 1] / np.where(valid, zs, 1.0)) + cy
    in_frame = (
        valid
        & (us >= central_margin * width)
        & (us <= (1.0 - central_margin) * width)
        & (vs >= central_margin * height)
        & (vs <= (1.0 - central_margin) * height)
    )
    n_in = int(np.sum(in_frame))
    if n_in == 0:
        return {
            "visible": False,
            "mode": mode,
            "bearing_deg": round(float(bearing_deg), 2),
            "dist_xy_m": round(float(dist_xy_m), 3),
            "unocc_pts": 0,
            "est_px": 0.0,
            "valid_depth_ratio": round(valid_depth_ratio, 3),
        }

    geom_hit = np.zeros(1, dtype=np.int32)
    unoccluded = np.zeros(len(pts_world), dtype=bool)
    for pi in np.where(in_frame)[0]:
        vec = pts_world[pi] - cam_origin
        dist = float(np.linalg.norm(vec))
        if dist < 1e-4:
            continue
        ray_dir = vec / dist
        hd = mujoco.mj_ray(model, data, cam_origin, ray_dir, None, 1, int(torso_id), geom_hit)
        hit_g = int(geom_hit[0])
        if mode == "support_footprint":
            if hd >= 0.0 and hit_g in allow_gids:
                hit_pt = cam_origin + float(hd) * ray_dir
                z_hi_fp = max(_SUPPORT_Z_LO, float(target_pos[2]))
                if (
                    math.hypot(float(hit_pt[0] - target_pos[0]), float(hit_pt[1] - target_pos[1]))
                    <= fp_radius + _SUPPORT_EPS
                    and (_SUPPORT_Z_LO - _SUPPORT_EPS) <= float(hit_pt[2]) <= (z_hi_fp + _SUPPORT_EPS)
                ):
                    unoccluded[pi] = True
        elif hd < 0 or hd >= dist - ray_tol or hit_g in allow_gids:
            unoccluded[pi] = True

    unocc_pts = int(np.sum(unoccluded))
    if unocc_pts == 0:
        est_px = 0.0
    else:
        unocc_ratio = unocc_pts / max(1, n_in)
        u_vis = np.clip(us[unoccluded], 0, width)
        v_vis = np.clip(vs[unoccluded], 0, height)
        if unocc_pts == 1:
            r_px = fx * mean_half / float(zs[unoccluded][0])
            est_px = float(math.pi * r_px * r_px * unocc_ratio)
        else:
            u_span = max(1.0, float(u_vis.max() - u_vis.min()))
            v_span = max(1.0, float(v_vis.max() - v_vis.min()))
            est_px = u_span * v_span * unocc_ratio

    visible = bool(
        unocc_pts >= min_pts_req
        and est_px >= eff_min_px
        and valid_depth_ratio >= float(min_depth_ratio)
    )
    return {
        "visible": visible,
        "mode": mode,
        "bearing_deg": round(float(bearing_deg), 2),
        "dist_xy_m": round(float(dist_xy_m), 3),
        "unocc_pts": unocc_pts,
        "est_px": round(float(est_px), 1),
        "valid_depth_ratio": round(valid_depth_ratio, 3),
    }


def check_spawn_collision_free(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    max_penetration_m: float = 0.015,
) -> bool:
    """Return True iff the robot has no forbidden environment contacts at the current ``data`` pose."""
    robot_bodies = _robot_body_ids(model)
    if not robot_bodies:
        raise ValueError("cannot resolve robot body subtree for spawn collision check")
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        in1, in2 = (b1 in robot_bodies), (b2 in robot_bodies)
        if in1 == in2:
            continue
        rb, rg, eb, eg = (b1, g1, b2, g2) if in1 else (b2, g2, b1, g1)
        rb_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, rb) or "").lower()
        rg_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, rg) or "").lower()
        eb_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, eb) or "").lower()
        eg_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, eg) or "").lower()
        is_floor = ("floor" in eg_name) or ("ground" in eg_name) or ("floor" in eb_name) or ("ground" in eb_name)
        is_foot = ("foot" in rg_name) or ("ankle" in rg_name) or ("foot" in rb_name) or ("ankle" in rb_name)
        if is_floor and is_foot:
            continue
        if is_floor:
            if float(con.dist) < -float(max_penetration_m):
                return False
        else:
            if float(con.dist) < 0.005 or float(con.dist) < -float(max_penetration_m):
                return False
    return True


def make_in_fov_grid_edges(
    dr_policy: dict,
    *,
    dx_bins: int = 3,
    dy_bins: int = 3,
    bearing_bins: int = 4,
    bearing_range: tuple[float, float] | None = None,
) -> dict:
    """Build explicit canonical bin edges for In-FOV coverage & entropy evaluation."""
    dx_lo, dx_hi = dr_policy.get("in_fov_dx_range", [-0.25, 0.35])
    dy_lo, dy_hi = dr_policy.get("in_fov_dy_range", [-0.30, 0.30])
    if bearing_range is not None:
        b_lo, b_hi = float(bearing_range[0]), float(bearing_range[1])
    elif dr_policy.get("max_initial_bearing_deg") is not None:
        bmax = abs(float(dr_policy["max_initial_bearing_deg"]))
        b_lo, b_hi = -bmax, bmax
    else:
        b_lo, b_hi = -45.0, 45.0
    if b_hi - b_lo < 1e-3:
        b_lo, b_hi = b_lo - 1.0, b_hi + 1.0
    return {
        "dx_edges": [round(float(x), 4) for x in np.linspace(float(dx_lo), float(dx_hi), max(1, int(dx_bins)) + 1)],
        "dy_edges": [round(float(y), 4) for y in np.linspace(float(dy_lo), float(dy_hi), max(1, int(dy_bins)) + 1)],
        "bearing_edges": [round(float(b), 4) for b in np.linspace(b_lo, b_hi, max(1, int(bearing_bins)) + 1)],
    }


def _bin_index(val: float, edges: Sequence[float]) -> int | None:
    if len(edges) < 2:
        return None
    if val < float(edges[0]) - 1e-9 or val > float(edges[-1]) + 1e-9:
        return None
    idx = int(np.searchsorted(edges, val, side="right")) - 1
    return max(0, min(len(edges) - 2, idx))


def in_fov_bin_key(dx: float, dy: float, bearing_deg: float, grid_edges: dict) -> str | None:
    """Map ``(dx, dy, bearing_deg)`` into its canonical ``dx{i}_dy{j}_b{k}`` grid cell or ``None`` if out of bounds."""
    ix = _bin_index(float(dx), grid_edges["dx_edges"])
    iy = _bin_index(float(dy), grid_edges["dy_edges"])
    ib = _bin_index(float(bearing_deg), grid_edges["bearing_edges"])
    if ix is None or iy is None or ib is None:
        return None
    return f"dx{ix}_dy{iy}_b{ib}"


def out_of_fov_sector_key(
    bearing_deg: float,
    sectors: Sequence[Sequence[float]],
) -> tuple[str, str] | None:
    """Map torso-frame ``bearing_deg`` into ``(sector_id, mirror_abs_band)`` e.g. ``('[-75,-55]', 'abs_55_75')``."""
    b = ((float(bearing_deg) + 180.0) % 360.0) - 180.0
    for sec in sectors:
        lo, hi = float(min(sec[0], sec[1])), float(max(sec[0], sec[1]))
        if lo - 1e-9 <= b <= hi + 1e-9:
            a_lo, a_hi = sorted((int(round(abs(lo))), int(round(abs(hi)))))
            return f"[{int(round(lo))},{int(round(hi))}]", f"abs_{a_lo}_{a_hi}"
    return None


def sample_causal_dr_from_model(
    model: mujoco.MjModel,
    base_qpos: np.ndarray,
    target_gid: int,
    target_geom_set: set[int] | Sequence[int],
    spec: TaskSpec,
    *,
    camera_profile: str = "zed_mini",
    mode: str = "in_fov",
    count: int = 16,
    seed: int = 0,
    episodes: Sequence[int] | None = None,
    dx_bins: int = 2,
    dy_bins: int = 2,
    bearing_bins: int = 3,
    episode_qpos_map: dict[int, np.ndarray] | None = None,
) -> dict:
    """Pure MuJoCo offline stratified sampler producing collision-free, causal-compliant spawn poses."""
    if mode not in ("in_fov", "out_of_fov"):
        raise ValueError(f"mode must be 'in_fov' or 'out_of_fov', got {mode!r}")

    dr_policy = dict(spec.dr_policy or {})
    landmark_mode = str(dr_policy.get("approach_landmark", "target"))
    max_bearing = dr_policy.get("max_initial_bearing_deg")
    tset = {int(g) for g in target_geom_set} if target_geom_set else set(resolve_target_geoms(model, int(target_gid)))

    data = mujoco.MjData(model)
    apply_local_spawn_offset(model, data, base_qpos)
    col_gids_cache = None
    if landmark_mode == "support_footprint":
        tpos = np.mean([data.geom_xpos[g] for g in sorted(tset)], axis=0)
        col_gids_cache = support_column_geoms(model, data, tpos, exclude_gids=tset)

    rng = np.random.default_rng(int(seed))
    ep_list = list(episodes) if episodes is not None else list(range(max(1, int(count))))
    if not ep_list:
        ep_list = [0]
    if episode_qpos_map is not None:
        missing_eps = sorted({int(e) for e in ep_list} - set(episode_qpos_map.keys()))
        if missing_eps:
            raise KeyError(f"episode_qpos_map missing required episodes: {missing_eps}")

    if mode == "in_fov":
        dx_lo, dx_hi = dr_policy.get("in_fov_dx_range", [-0.25, 0.35])
        dy_lo, dy_hi = dr_policy.get("in_fov_dy_range", [-0.30, 0.30])
        yaw_lo, yaw_hi = dr_policy.get("in_fov_yaw_range", [-42.0, 42.0])
        dx_grid = np.linspace(float(dx_lo), float(dx_hi), max(5, int(dx_bins) * 2 + 1))
        dy_grid = np.linspace(float(dy_lo), float(dy_hi), max(5, int(dy_bins) * 2 + 1))
        yaw_grid = np.linspace(float(yaw_lo), float(yaw_hi), max(11, int(bearing_bins) * 3 + 3))

        rejection_counts = {"collision": 0, "invisible": 0, "bearing_exceeded": 0, "valid": 0}
        valid_cands: list[dict] = []
        for dx in dx_grid:
            for dy in dy_grid:
                for yaw in yaw_grid:
                    apply_local_spawn_offset(model, data, base_qpos, dx=float(dx), dy=float(dy), yaw_deg=float(yaw))
                    if not check_spawn_collision_free(model, data):
                        rejection_counts["collision"] += 1
                        continue
                    vis = check_landmark_visibility(
                        model,
                        data,
                        int(target_gid),
                        tset,
                        camera_profile,
                        mode=landmark_mode,
                        col_gids_cache=col_gids_cache,
                    )
                    if not vis["visible"]:
                        rejection_counts["invisible"] += 1
                        continue
                    if max_bearing is not None and abs(float(vis["bearing_deg"])) > float(max_bearing):
                        rejection_counts["bearing_exceeded"] += 1
                        continue
                    rejection_counts["valid"] += 1
                    valid_cands.append(
                        {
                            "spawn_dx": round(float(dx), 4),
                            "spawn_dy": round(float(dy), 4),
                            "spawn_yaw_deg": round(float(yaw), 2),
                            "initial_bearing_deg": float(vis["bearing_deg"]),
                            "initial_dist_xy_m": float(vis["dist_xy_m"]),
                        }
                    )

        if max_bearing is not None:
            b_range: tuple[float, float] = (-abs(float(max_bearing)), abs(float(max_bearing)))
        elif valid_cands:
            bs = [c["initial_bearing_deg"] for c in valid_cands]
            b_range = (min(bs), max(bs))
        else:
            b_range = (-45.0, 45.0)
        grid_edges = make_in_fov_grid_edges(
            dr_policy,
            dx_bins=dx_bins,
            dy_bins=dy_bins,
            bearing_bins=bearing_bins,
            bearing_range=b_range,
        )

        by_bin: dict[str, list[dict]] = {}
        for cand in valid_cands:
            bkey = in_fov_bin_key(cand["spawn_dx"], cand["spawn_dy"], cand["initial_bearing_deg"], grid_edges)
            if bkey is not None:
                by_bin.setdefault(bkey, []).append(cand)

        valid_bins = sorted(by_bin.keys())
        bin_order = list(valid_bins)
        rng.shuffle(bin_order)
        shuffled_by_bin: dict[str, list[dict]] = {}
        for bkey in bin_order:
            items = list(by_bin[bkey])
            idx_order = rng.permutation(len(items))
            shuffled_by_bin[bkey] = [items[int(i)] for i in idx_order]

        samples: list[dict] = []
        cursors = {bkey: 0 for bkey in bin_order}
        if bin_order:
            for i in range(int(count)):
                ep = int(ep_list[i % len(ep_list)])
                ep_q0 = episode_qpos_map[ep] if episode_qpos_map is not None else None
                ep_col_cache = col_gids_cache
                if ep_q0 is not None and landmark_mode == "support_footprint":
                    apply_local_spawn_offset(model, data, ep_q0)
                    ep_tpos = np.mean([data.geom_xpos[g] for g in sorted(tset)], axis=0)
                    ep_col_cache = support_column_geoms(model, data, ep_tpos, exclude_gids=tset)
                chosen = None
                for bin_offset in range(len(bin_order)):
                    bkey = bin_order[(i + bin_offset) % len(bin_order)]
                    pool = shuffled_by_bin[bkey]
                    start_cur = cursors[bkey]
                    for step in range(len(pool)):
                        cand = pool[(start_cur + step) % len(pool)]
                        if ep_q0 is None:
                            cursors[bkey] = start_cur + step + 1
                            chosen = (bkey, cand["spawn_dx"], cand["spawn_dy"], cand["spawn_yaw_deg"], cand["initial_bearing_deg"], cand["initial_dist_xy_m"])
                            break
                        apply_local_spawn_offset(model, data, ep_q0, dx=cand["spawn_dx"], dy=cand["spawn_dy"], yaw_deg=cand["spawn_yaw_deg"])
                        if not check_spawn_collision_free(model, data):
                            rejection_counts["episode_jitter_collision"] = rejection_counts.get("episode_jitter_collision", 0) + 1
                            continue
                        ep_vis = check_landmark_visibility(model, data, int(target_gid), tset, camera_profile, mode=landmark_mode, col_gids_cache=ep_col_cache)
                        if not ep_vis["visible"]:
                            rejection_counts["episode_jitter_invisible"] = rejection_counts.get("episode_jitter_invisible", 0) + 1
                            continue
                        ep_b = float(ep_vis["bearing_deg"])
                        if max_bearing is not None and abs(ep_b) > float(max_bearing):
                            rejection_counts["episode_jitter_bearing"] = rejection_counts.get("episode_jitter_bearing", 0) + 1
                            continue
                        ep_bin = in_fov_bin_key(cand["spawn_dx"], cand["spawn_dy"], ep_b, grid_edges)
                        if ep_bin != bkey:
                            rejection_counts["episode_jitter_bin_shift"] = rejection_counts.get("episode_jitter_bin_shift", 0) + 1
                            continue
                        cursors[bkey] = start_cur + step + 1
                        chosen = (ep_bin, cand["spawn_dx"], cand["spawn_dy"], cand["spawn_yaw_deg"], ep_b, float(ep_vis["dist_xy_m"]))
                        break
                    if chosen is not None:
                        break
                if chosen is None:
                    raise RuntimeError(f"could not find valid in_fov candidate for {spec.task_id} episode={ep}")
                c_bin, c_dx, c_dy, c_yaw, c_b, c_d = chosen
                samples.append(
                    {
                        "episode": ep,
                        "spawn_dx": c_dx,
                        "spawn_dy": c_dy,
                        "spawn_yaw_deg": c_yaw,
                        "initial_bearing_deg": c_b,
                        "initial_dist_xy_m": c_d,
                        "dr_bin": c_bin,
                        "dr_mode": "in_fov",
                    }
                )
        return {
            "mode": "in_fov",
            "samples": samples,
            "grid_edges": grid_edges,
            "valid_bins": valid_bins,
            "rejection_counts": rejection_counts,
        }

    # mode == "out_of_fov"
    if not dr_policy.get("allow_out_of_fov_sweep", True):
        raise ValueError(f"out_of_fov sweep disallowed by dr_policy for task {spec.task_id!r}")

    sweep_dir = parse_strict_sweep_dir(dr_policy.get("sweep_dir", 1), allow_none=False)
    assert sweep_dir is not None
    sectors = dr_policy.get("out_of_fov_bearing_sectors") or [
        [-105.0, -80.0],
        [-75.0, -55.0],
        [55.0, 75.0],
        [80.0, 105.0],
    ]

    rejection_counts = {"collision": 0, "visible": 0, "outside_sector": 0, "valid": 0}
    sector_cands: dict[tuple[str, int], list[dict]] = {}
    sector_id_map: dict[tuple[str, int], str] = {}

    for yaw in np.linspace(-175.0, 175.0, 71):
        apply_local_spawn_offset(model, data, base_qpos, dx=0.0, dy=0.0, yaw_deg=float(yaw))
        if not check_spawn_collision_free(model, data):
            rejection_counts["collision"] += 1
            continue
        vis = check_landmark_visibility(
            model,
            data,
            int(target_gid),
            tset,
            camera_profile,
            mode=landmark_mode,
            col_gids_cache=col_gids_cache,
        )
        if vis["visible"]:
            rejection_counts["visible"] += 1
            continue
        skey = out_of_fov_sector_key(float(vis["bearing_deg"]), sectors)
        if skey is None:
            rejection_counts["outside_sector"] += 1
            continue
        sec_id, band = skey
        sign = 1 if float(vis["bearing_deg"]) > 0.0 else -1
        rejection_counts["valid"] += 1
        sector_id_map[(band, sign)] = sec_id
        sector_cands.setdefault((band, sign), []).append(
            {
                "spawn_dx": 0.0,
                "spawn_dy": 0.0,
                "spawn_yaw_deg": round(float(yaw), 2),
                "initial_bearing_deg": float(vis["bearing_deg"]),
                "initial_dist_xy_m": float(vis["dist_xy_m"]),
                "dr_bin": sec_id,
                "mirror_abs_band": band,
            }
        )

    all_bands = sorted({band for (band, _sign) in sector_cands})
    paired_bands = [b for b in all_bands if sector_cands.get((b, -1)) and sector_cands.get((b, 1))]
    valid_bins = sorted({sector_id_map[(b, s)] for b in paired_bands for s in (-1, 1)})

    shuffled_sec: dict[tuple[str, int], list[dict]] = {}
    for b in paired_bands:
        for s in (-1, 1):
            items = list(sector_cands[(b, s)])
            order = rng.permutation(len(items))
            shuffled_sec[(b, s)] = [items[int(i)] for i in order]

    n_pairs = int(count) // 2
    samples = []
    cursors_sec = {(b, s): 0 for b in paired_bands for s in (-1, 1)}
    if paired_bands:
        for pair_i in range(n_pairs):
            band = paired_bands[pair_i % len(paired_bands)]
            ep = int(ep_list[pair_i % len(ep_list)])
            ep_q0 = episode_qpos_map[ep] if episode_qpos_map is not None else None
            ep_col_cache = col_gids_cache
            if ep_q0 is not None and landmark_mode == "support_footprint":
                apply_local_spawn_offset(model, data, ep_q0)
                ep_tpos = np.mean([data.geom_xpos[g] for g in sorted(tset)], axis=0)
                ep_col_cache = support_column_geoms(model, data, ep_tpos, exclude_gids=tset)
            mgroup = f"ep{ep:02d}_{band}"
            for sign in (-1, 1):
                pool = shuffled_sec[(band, sign)]
                start_cur = cursors_sec[(band, sign)]
                picked = None
                for step in range(len(pool)):
                    cand = pool[(start_cur + step) % len(pool)]
                    if ep_q0 is None:
                        cursors_sec[(band, sign)] = start_cur + step + 1
                        picked = (cand["spawn_yaw_deg"], cand["initial_bearing_deg"], cand["initial_dist_xy_m"], cand["dr_bin"])
                        break
                    apply_local_spawn_offset(model, data, ep_q0, dx=0.0, dy=0.0, yaw_deg=cand["spawn_yaw_deg"])
                    if not check_spawn_collision_free(model, data):
                        rejection_counts["episode_jitter_collision"] = rejection_counts.get("episode_jitter_collision", 0) + 1
                        continue
                    ep_vis = check_landmark_visibility(model, data, int(target_gid), tset, camera_profile, mode=landmark_mode, col_gids_cache=ep_col_cache)
                    if ep_vis["visible"]:
                        rejection_counts["episode_jitter_visible"] = rejection_counts.get("episode_jitter_visible", 0) + 1
                        continue
                    ep_b = float(ep_vis["bearing_deg"])
                    ep_skey = out_of_fov_sector_key(ep_b, sectors)
                    if ep_skey is None or ep_skey[1] != band or (1 if ep_b > 0.0 else -1) != sign:
                        rejection_counts["episode_jitter_sector_shift"] = rejection_counts.get("episode_jitter_sector_shift", 0) + 1
                        continue
                    cursors_sec[(band, sign)] = start_cur + step + 1
                    picked = (cand["spawn_yaw_deg"], ep_b, float(ep_vis["dist_xy_m"]), ep_skey[0])
                    break
                if picked is None:
                    raise RuntimeError(f"could not find valid out_of_fov candidate for {spec.task_id} episode={ep} band={band} sign={sign}")
                p_yaw, p_b, p_d, p_bin = picked
                arc_side = "short" if (p_b * sweep_dir > 0.0) else "long"
                samples.append(
                    {
                        "episode": ep,
                        "spawn_dx": 0.0,
                        "spawn_dy": 0.0,
                        "spawn_yaw_deg": p_yaw,
                        "initial_bearing_deg": p_b,
                        "initial_dist_xy_m": p_d,
                        "dr_mode": "out_of_fov",
                        "sweep_dir": sweep_dir,
                        "arc_side": arc_side,
                        "dr_bin": p_bin,
                        "mirror_abs_band": band,
                        "mirror_group": mgroup,
                    }
                )
    return {
        "mode": "out_of_fov",
        "samples": samples,
        "sectors": [list(s) for s in sectors],
        "valid_bins": valid_bins,
        "rejection_counts": rejection_counts,
    }


def _is_audited(r: dict) -> bool:
    return (
        not r.get("audit_error")
        and isinstance(r.get("v_semantic_passed"), bool)
        and isinstance(r.get("v_causal_passed"), bool)
    )


def _is_causal_passed(r: dict) -> bool:
    return bool(r.get("passed_vla") and _is_audited(r) and r["v_semantic_passed"] and r["v_causal_passed"])


def _is_pre_gate_passed(r: dict) -> bool:
    if "passed_vla_pre_causal" in r and r["passed_vla_pre_causal"] is not None:
        return bool(r["passed_vla_pre_causal"])
    return bool(r.get("passed_vla"))


def _task_policy_sweep_dir(task: str, sweep_dir_by_task: dict[str, int] | None = None) -> int:
    if sweep_dir_by_task and task in sweep_dir_by_task:
        val = parse_strict_sweep_dir(sweep_dir_by_task[task], allow_none=False, label=f"sweep_dir[{task}]")
        assert val is not None
        return val
    contract = LOCOMANILAB_CONTRACTS.get(task) or {}
    val = parse_strict_sweep_dir((contract.get("dr_policy") or {}).get("sweep_dir", 1), allow_none=False)
    assert val is not None
    return val


def balance_mirror_episodes(results: Sequence[dict], *, require_matched_reset: bool = False) -> list[dict]:
    """Keep all compliant non-``out_of_fov`` episodes plus 1:1 balanced ``short``/``long`` ``out_of_fov`` episodes.

    Matched-reset ``mirror_group`` pairs are prioritized before equal-count band pairing.
    """
    kept: list[dict] = []
    oof_groups: dict[tuple[str, str], dict[str, list[dict]]] = {}
    for r in sorted(results, key=lambda x: str(x.get("id", ""))):
        if not _is_causal_passed(r):
            continue
        if r.get("dr_mode") != "out_of_fov":
            kept.append(r)
            continue
        task = str(r.get("task", ""))
        dr_bin = r.get("dr_bin")
        band = r.get("mirror_abs_band")
        side = str(r.get("arc_side") or "")
        if not dr_bin or not isinstance(band, str) or not band or band == "unknown" or side not in ("short", "long"):
            continue
        bucket = oof_groups.setdefault((task, band), {"short": [], "long": []})
        bucket[side].append(r)

    for _key in sorted(oof_groups.keys()):
        bucket = oof_groups[_key]
        shorts = sorted(bucket["short"], key=lambda x: str(x.get("id", "")))
        longs = sorted(bucket["long"], key=lambda x: str(x.get("id", "")))
        used_s: set[int] = set()
        used_l: set[int] = set()
        long_by_mg: dict[str, list[tuple[int, dict]]] = {}
        for li, lr in enumerate(longs):
            mg = lr.get("mirror_group")
            if mg:
                long_by_mg.setdefault(str(mg), []).append((li, lr))
        for si, sr in enumerate(shorts):
            mg = sr.get("mirror_group")
            if mg and long_by_mg.get(str(mg)):
                li, lr = long_by_mg[str(mg)].pop(0)
                kept.extend([sr, lr])
                used_s.add(si)
                used_l.add(li)
        if not require_matched_reset:
            rem_s = [r for si, r in enumerate(shorts) if si not in used_s]
            rem_l = [r for li, r in enumerate(longs) if li not in used_l]
            k = min(len(rem_s), len(rem_l))
            kept.extend(rem_s[:k])
            kept.extend(rem_l[:k])

    kept.sort(key=lambda x: str(x.get("id", "")))
    return kept


def _bucket_of(r: dict) -> str:
    mode = r.get("dr_mode") or r.get("dr_bucket")
    if mode in ("nominal", "in_fov", "out_of_fov"):
        return str(mode)
    dx = abs(float(r.get("spawn_dx", 0.0) or 0.0))
    dy = abs(float(r.get("spawn_dy", 0.0) or 0.0))
    yaw = abs(float(r.get("spawn_yaw_deg", 0.0) or 0.0))
    if dx < 1e-6 and dy < 1e-6 and yaw < 1e-6:
        return "nominal"
    if r.get("started_out_of_fov"):
        return "out_of_fov"
    return "in_fov"


def _valid_bins_for_task(valid_bins_by_task: dict | None, task: str) -> tuple[list[str], list[str]]:
    if not valid_bins_by_task or task not in valid_bins_by_task:
        return [], []
    entry = valid_bins_by_task[task]
    if isinstance(entry, dict):
        return list(entry.get("in_fov") or []), list(entry.get("out_of_fov") or [])
    return list(entry or []), []


def _shannon_h_norm(counts: Counter, valid_bins: Sequence[str]) -> float | None:
    k = len(valid_bins)
    if k == 0:
        return None
    if k == 1:
        return 1.0 if counts.get(valid_bins[0], 0) > 0 else 0.0
    total = sum(counts.get(b, 0) for b in valid_bins)
    if total == 0:
        return 0.0
    h = 0.0
    for b in valid_bins:
        c = counts.get(b, 0)
        if c > 0:
            p = c / total
            h -= p * math.log(p)
    return float(h / math.log(k))


def _summarize_group(
    rows: Sequence[dict],
    *,
    valid_in_fov_bins: Sequence[str] = (),
    valid_oof_bins: Sequence[str] = (),
    min_per_bin: int = 1,
    sweep_dir_by_task: dict[str, int] | None = None,
) -> dict:
    total = len(rows)
    audited_rows = [r for r in rows if _is_audited(r)]
    missing_audit_count = total - len(audited_rows)
    pre_gate_passed = [r for r in audited_rows if _is_pre_gate_passed(r)]
    causal_passed = [r for r in audited_rows if _is_causal_passed(r)]
    strict_passed = [r for r in causal_passed if not r.get("exceeded_step_budget")]

    # Split by mode bucket (all yield stats strictly reflect post-gate causal_passed for cohort parity)
    buckets: dict[str, dict] = {}
    for bname in ("nominal", "in_fov", "out_of_fov"):
        brows = [r for r in rows if _bucket_of(r) == bname]
        bpre = [r for r in brows if _is_audited(r) and _is_pre_gate_passed(r)]
        bpass = [r for r in brows if _is_causal_passed(r)]
        bstrict = [r for r in bpass if not r.get("exceeded_step_budget")]
        bdict: dict = {
            "attempted": len(brows),
            "passed_pre_gate": len(bpre),
            "passed_vla": len(bpass),
            "pre_gate_yield_rate": round(len(bpre) / len(brows), 3) if brows else None,
            "yield_rate": round(len(bpass) / len(brows), 3) if brows else None,
            "strict_budget_yield_rate": round(len(bstrict) / len(brows), 3) if brows else None,
        }
        if bname == "out_of_fov":
            def _valid_oof_sector(r: dict) -> bool:
                band = r.get("mirror_abs_band")
                return bool(r.get("dr_bin") and isinstance(band, str) and band and band != "unknown")

            short_all = [r for r in brows if r.get("arc_side") == "short" and _valid_oof_sector(r)]
            long_all = [r for r in brows if r.get("arc_side") == "long" and _valid_oof_sector(r)]
            short_pass = [r for r in short_all if _is_causal_passed(r)]
            long_pass = [r for r in long_all if _is_causal_passed(r)]
            band_pairs: dict[tuple[str, str], dict[str, int]] = {}
            mg_pairs: dict[tuple[str, str, str], dict[str, int]] = {}
            for r in bpass:
                side = r.get("arc_side")
                if side in ("short", "long") and _valid_oof_sector(r):
                    band = str(r["mirror_abs_band"])
                    tkey = str(r.get("task", ""))
                    key = (tkey, band)
                    cnts = band_pairs.setdefault(key, {"short": 0, "long": 0})
                    cnts[side] += 1
                    mg = r.get("mirror_group")
                    if mg:
                        mcnts = mg_pairs.setdefault((tkey, band, str(mg)), {"short": 0, "long": 0})
                        mcnts[side] += 1
            band_balanced = sum(min(v["short"], v["long"]) for v in band_pairs.values())
            matched_reset = sum(min(v["short"], v["long"]) for v in mg_pairs.values())
            bdict["yield_short_arc"] = round(len(short_pass) / len(short_all), 3) if short_all else None
            bdict["yield_long_arc"] = round(len(long_pass) / len(long_all), 3) if long_all else None
            bdict["mirror_passed_counts"] = {
                "short": len(short_pass),
                "long": len(long_pass),
                "matched_reset_pairs": int(matched_reset),
                "equal_count_per_band_pairs": int(band_balanced),
            }
        buckets[bname] = bdict

    # CVC and H_norm on post-gate compliant episodes
    in_fov_bin_counts: Counter = Counter()
    oof_bin_counts: Counter = Counter()
    valid_in_set = set(valid_in_fov_bins)
    valid_oof_set = set(valid_oof_bins)
    for r in causal_passed:
        bkey = r.get("dr_bin")
        if not bkey:
            continue
        bmode = _bucket_of(r)
        if bmode == "out_of_fov" and (not valid_oof_set or bkey in valid_oof_set):
            oof_bin_counts[bkey] += 1
        elif bmode in ("in_fov", "nominal") and (not valid_in_set or bkey in valid_in_set):
            in_fov_bin_counts[bkey] += 1

    cvc_in_fov = (
        round(
            sum(1 for b in valid_in_fov_bins if in_fov_bin_counts.get(b, 0) >= int(min_per_bin))
            / len(valid_in_fov_bins),
            4,
        )
        if valid_in_fov_bins
        else None
    )
    cvc_out_of_fov = (
        round(
            sum(1 for b in valid_oof_bins if oof_bin_counts.get(b, 0) >= int(min_per_bin))
            / len(valid_oof_bins),
            4,
        )
        if valid_oof_bins
        else None
    )
    h_norm_raw = _shannon_h_norm(in_fov_bin_counts, valid_in_fov_bins)
    h_norm = round(h_norm_raw, 4) if h_norm_raw is not None else None

    # Pre-gate CLR/SCR measure raw teacher compliance identically across baseline and current cohorts.
    clr_pre = (
        round(sum(1 for r in pre_gate_passed if not r["v_causal_passed"]) / len(pre_gate_passed), 4)
        if pre_gate_passed
        else None
    )
    scr_pre = (
        round(sum(1 for r in pre_gate_passed if r["v_semantic_passed"]) / len(pre_gate_passed), 4)
        if pre_gate_passed
        else None
    )
    clr_post = (
        round(sum(1 for r in causal_passed if not r["v_causal_passed"]) / len(causal_passed), 4)
        if causal_passed
        else None
    )
    scr_post = (
        round(sum(1 for r in causal_passed if r["v_semantic_passed"]) / len(causal_passed), 4)
        if causal_passed
        else None
    )

    # Started-out-of-FOV turn metrics against canonical TASK policy sweep_dir (never per-row ep_meta sweep_dir)
    def _dir_rates(items: list[tuple[dict, int]]) -> dict:
        if not items:
            return {"n": 0, "oracle_sign_rate": None, "sweep_dir_constancy": None}
        oracle_ok = sum(
            1
            for r, d in items
            if r.get("initial_bearing_deg") is not None
            and float(r["initial_bearing_deg"]) != 0.0
            and (d * float(r["initial_bearing_deg"]) > 0.0)
        )
        oracle_den = sum(
            1 for r, _d in items if r.get("initial_bearing_deg") is not None and float(r["initial_bearing_deg"]) != 0.0
        )
        const_ok = sum(1 for r, d in items if d == _task_policy_sweep_dir(str(r.get("task", "")), sweep_dir_by_task))
        return {
            "n": len(items),
            "oracle_sign_rate": round(oracle_ok / oracle_den, 4) if oracle_den else None,
            "sweep_dir_constancy": round(const_ok / len(items), 4),
        }

    started_oof = [r for r in audited_rows if r.get("started_out_of_fov")]
    phys_items: list[tuple[dict, int]] = []
    cmd_items: list[tuple[dict, int]] = []
    comb_items: list[tuple[dict, int]] = []
    for r in started_oof:
        pd = int(r.get("observed_turn_dir") or 0)
        ft = r.get("first_turn_deg")
        cd = (1 if float(ft) > 0.0 else -1) if (ft is not None and abs(float(ft)) > 5.0) else 0
        if pd in (-1, 1):
            phys_items.append((r, pd))
        if cd in (-1, 1):
            cmd_items.append((r, cd))
        eff_d = pd if pd in (-1, 1) else cd
        if eff_d in (-1, 1):
            comb_items.append((r, eff_d))

    phys_rates = _dir_rates(phys_items)
    cmd_rates = _dir_rates(cmd_items)
    comb_rates = _dir_rates(comb_items)
    ratios = [
        float(r["pre_lockon_ratio"])
        for r in started_oof
        if r.get("pre_lockon_ratio") is not None
    ]
    pre_lockon_median = round(float(np.median(ratios)), 4) if ratios else None
    pre_lockon_p95 = round(float(np.percentile(ratios, 95)), 4) if ratios else None

    wall_passed = [float(r["wall_s"]) for r in causal_passed if r.get("wall_s") is not None]
    avg_wall_s_passed = round(sum(wall_passed) / len(wall_passed), 2) if wall_passed else None

    v5_vals = [float(r["v5_pass_rate"]) for r in rows if r.get("v5_pass_rate") is not None]
    v5_mean = round(sum(v5_vals) / len(v5_vals), 3) if v5_vals else None

    fail_hist = Counter(
        code
        for r in rows
        if not _is_causal_passed(r)
        for code in (r.get("failure_reasons") or (["audit:missing"] if not _is_audited(r) else ["unknown"]))
    )

    return {
        "total_attempted": total,
        "missing_audit_count": missing_audit_count,
        "total_passed_pre_gate": len(pre_gate_passed),
        "pre_gate_yield_rate": round(len(pre_gate_passed) / total, 3) if total else 0.0,
        "total_passed_vla": len(causal_passed),
        "yield_rate": round(len(causal_passed) / total, 3) if total else 0.0,
        "strict_budget_yield_rate": round(len(strict_passed) / total, 3) if total else 0.0,
        "nominal": buckets["nominal"],
        "in_fov": buckets["in_fov"],
        "out_of_fov": buckets["out_of_fov"],
        "CVC": {
            "in_fov": cvc_in_fov,
            "out_of_fov": cvc_out_of_fov,
            "in_fov_covered": sum(1 for b in valid_in_fov_bins if in_fov_bin_counts.get(b, 0) >= int(min_per_bin)),
            "in_fov_total_valid": len(valid_in_fov_bins),
            "out_of_fov_covered": sum(1 for b in valid_oof_bins if oof_bin_counts.get(b, 0) >= int(min_per_bin)),
            "out_of_fov_total_valid": len(valid_oof_bins),
            "min_per_bin": int(min_per_bin),
        },
        "H_norm": h_norm,
        "CLR": clr_pre,
        "SCR": scr_pre,
        "CLR_post_gate": clr_post,
        "SCR_post_gate": scr_post,
        "raw_out_of_fov_oracle_sign_rate": comb_rates["oracle_sign_rate"],
        "sweep_dir_constancy": comb_rates["sweep_dir_constancy"],
        "raw_turn_metrics": {
            "combined": comb_rates,
            "physics": phys_rates,
            "command": cmd_rates,
        },
        "started_out_of_fov_count": len(started_oof),
        "pre_lockon_ratio_median": pre_lockon_median,
        "pre_lockon_ratio_p95": pre_lockon_p95,
        "avg_wall_s_passed": avg_wall_s_passed,
        "v5_mean_robust_pass_rate": v5_mean,
        "failure_clusters": dict(fail_hist.most_common()),
    }


def compute_dr_metrics(
    results: Sequence[dict],
    *,
    valid_bins_by_task: dict | None = None,
    min_per_bin: int = 1,
    sweep_dir_by_task: dict[str, int] | None = None,
) -> dict:
    """Aggregate full-denominator Causal-DR metrics overall and ``by_task``."""
    tasks = sorted({str(r.get("task", "")) for r in results})
    by_task: dict[str, dict] = {}
    for task in tasks:
        trows = [r for r in results if str(r.get("task", "")) == task]
        v_in, v_oof = _valid_bins_for_task(valid_bins_by_task, task)
        by_task[task] = _summarize_group(
            trows,
            valid_in_fov_bins=v_in,
            valid_oof_bins=v_oof,
            min_per_bin=min_per_bin,
            sweep_dir_by_task=sweep_dir_by_task,
        )

    # Namespace bins by task for pooled overall CVC / H_norm
    pooled_rows = []
    pooled_valid_in: list[str] = []
    pooled_valid_oof: list[str] = []
    seen_tasks = set(tasks)
    if valid_bins_by_task:
        seen_tasks.update(valid_bins_by_task.keys())
    for task in sorted(seen_tasks):
        v_in, v_oof = _valid_bins_for_task(valid_bins_by_task, task)
        pooled_valid_in.extend(f"{task}::{b}" for b in v_in)
        pooled_valid_oof.extend(f"{task}::{b}" for b in v_oof)
    for r in results:
        rc = dict(r)
        if rc.get("dr_bin"):
            rc["dr_bin"] = f"{rc.get('task', '')}::{rc['dr_bin']}"
        pooled_rows.append(rc)

    overall = _summarize_group(
        pooled_rows,
        valid_in_fov_bins=pooled_valid_in,
        valid_oof_bins=pooled_valid_oof,
        min_per_bin=min_per_bin,
        sweep_dir_by_task=sweep_dir_by_task,
    )
    overall["by_task"] = by_task
    return overall
