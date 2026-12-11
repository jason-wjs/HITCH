"""Read-only semi-privileged scene oracle for P1 Robot-Dev Teachers.

Reads live simulator state exclusively from ``FrameRing`` (never mutates physics or teleports state).
Provides exact object geometry, articulated joint axes/handles, and live 3D raycast visibility checks
matching Verifier v2's ``V_vis`` camera model so Teachers enforce active look-before-act.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from wbc.core.frames import heading
from wbc.core.layout import SIDES
from wbc.dev.causal_dr import check_landmark_visibility, support_column_geoms
from wbc.eval.verifier import (
    _camera_params,
    _geom_half_extents,
    _resolve_geom_from_targets,
    _resolve_target_geom,
    _root_addresses,
    resolve_target_geoms,
)
from wbc.robot.hands import HANDS, current_hand
from wbc_link_server.sensors.frame_ring import FrameRing


def _wrap_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


class SceneOracle:
    """Read-only geometry, articulation, contact, and ZED/ego visibility oracle over a running sim."""

    def __init__(self, sim_dir: Path, *, hand_name: str | None = None, camera_profile: str = "zed_mini"):
        self.sim_dir = Path(sim_dir)
        self.camera_profile = camera_profile
        self.hand = HANDS.get(hand_name or current_hand().name, current_hand())
        self.model = mujoco.MjModel.from_xml_path(str(self.sim_dir / "scene.xml"))
        self.data = mujoco.MjData(self.model)
        self.ring = FrameRing(self.sim_dir / "camera_frames.npy")
        self.root_q, self.root_v = _root_addresses(self.model)
        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if self.torso_id < 0:
            self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot0_torso_link")
        targets_path = self.sim_dir / "scene_targets.json"
        self.targets: dict = json.loads(targets_path.read_text()) if targets_path.is_file() else {}
        self._allowed_geoms: dict[str, list[int]] = {}
        for side in SIDES:
            gids: set[int] = set()
            for mode in ("finger_pad", "palm", "forearm"):
                gids.update(self.hand.effector_geoms(self.model, side, mode))
            self._allowed_geoms[side] = sorted(gids)
        self._support_col_cache: dict[int, set[int]] = {}
        self.last_frame = 0
        self.last_time = 0.0
        self.sync()

    def current_stamp(self, retries: int = 30) -> tuple[int, float]:
        """Return the freshest seqlock-consistent ``(frame, sim_time)`` without mutating ``self.data``."""
        for _ in range(retries):
            try:
                row = self.ring.latest()
                return int(row["frame"]), float(row["time"])
            except ValueError:
                time.sleep(0.01)
        raise RuntimeError(f"could not read consistent frame from {self.ring.path}")

    def sync(self, retries: int = 30) -> float:
        """Load the freshest seqlock-consistent ``qpos`` from ``FrameRing`` and update kinematics."""
        for _ in range(retries):
            try:
                row = self.ring.latest()
                self.data.qpos[:] = row["qpos"]
                self.data.qvel[:] = row["qvel"]
                self.last_frame = int(row["frame"])
                self.last_time = float(row["time"])
                mujoco.mj_kinematics(self.model, self.data)
                return self.last_time
            except ValueError:
                time.sleep(0.01)
        raise RuntimeError(f"could not read consistent frame from {self.ring.path}")

    def list_roles(self) -> dict:
        return {
            "objects": sorted((self.targets.get("objects") or {}).keys()),
            "articulated": (self.targets.get("articulated") or {}).get("joint")
            if isinstance(self.targets.get("articulated"), dict)
            else None,
        }

    def robot_pose(self, *, obs_height_m: float | None = None) -> dict:
        """Current robot root pose in world W and helper transforms to observation frame O."""
        self.sync()
        p = self.data.qpos[self.root_q : self.root_q + 3].copy()
        q = self.data.qpos[self.root_q + 3 : self.root_q + 7].copy()
        yaw = float(heading(q))
        ground_z = float(p[2] - obs_height_m) if obs_height_m is not None else 0.0
        palms = {}
        for side in SIDES:
            for sname in (f"{side}_palm", f"robot0_{side}_palm"):
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, sname)
                if sid >= 0:
                    palms[side] = self.data.site_xpos[sid].copy()
                    break
        return {
            "pelvis_world": p,
            "pelvis_quat": q,
            "yaw_rad": yaw,
            "yaw_deg": math.degrees(yaw),
            "ground_z": ground_z,
            "palms_world": palms,
        }

    def world_to_obs(self, xyz_world: np.ndarray, *, obs_height_m: float | None = None) -> np.ndarray:
        """Convert a 3D world point W into HITCH's heading-aligned pelvis observation frame O (z=0 on ground)."""
        rp = self.robot_pose(obs_height_m=obs_height_m)
        p = rp["pelvis_world"]
        yaw = rp["yaw_rad"]
        dx = float(xyz_world[0] - p[0])
        dy = float(xyz_world[1] - p[1])
        c, s = math.cos(-yaw), math.sin(-yaw)
        ox = c * dx - s * dy
        oy = s * dx + c * dy
        oz = float(xyz_world[2] - rp["ground_z"])
        return np.array([ox, oy, oz], dtype=float)

    def world_vec_to_obs(self, vec_world: np.ndarray) -> np.ndarray:
        """Rotate a 3D direction vector from world W into observation frame O."""
        rp = self.robot_pose()
        yaw = rp["yaw_rad"]
        c, s = math.cos(-yaw), math.sin(-yaw)
        vx, vy, vz = float(vec_world[0]), float(vec_world[1]), float(vec_world[2])
        return np.array([c * vx - s * vy, s * vx + c * vy, vz], dtype=float)

    def resolve_geom(self, role: str) -> int:
        gid = _resolve_geom_from_targets(self.model, self.targets, role)
        if gid is None:
            gid = _resolve_target_geom(self.model, role)
        if gid is None:
            raise KeyError(f"cannot resolve scene role {role!r}; available={self.list_roles()}")
        return int(gid)

    def _body_aabb_world(self, bid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute world AABB (min, max, center) for body ``bid`` (and descendants if needed), preferring ``*_reg_bbox``."""
        bbox_geoms = []
        all_geoms = []
        bodies = {int(bid)}
        for g in range(self.model.ngeom):
            if int(self.model.geom_bodyid[g]) == bid:
                gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                all_geoms.append(g)
                if "reg_bbox" in gname:
                    bbox_geoms.append(g)
        if not all_geoms:
            changed = True
            while changed:
                changed = False
                for b in range(self.model.nbody):
                    if b not in bodies and int(self.model.body_parentid[b]) in bodies:
                        bodies.add(b)
                        changed = True
            for g in range(self.model.ngeom):
                if int(self.model.geom_bodyid[g]) in bodies:
                    all_geoms.append(g)
        use_geoms = bbox_geoms if bbox_geoms else all_geoms
        pts = []
        for g in use_geoms:
            half = _geom_half_extents(self.model, g)
            rot = self.data.geom_xmat[g].reshape(3, 3)
            pos = self.data.geom_xpos[g]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        pts.append(pos + rot @ (half * np.array([sx, sy, sz])))
        if not pts:
            c = self.data.xpos[bid].copy()
            return c - 0.04, c + 0.04, c
        arr = np.asarray(pts, dtype=float)
        mn, mx = arr.min(axis=0), arr.max(axis=0)
        return mn, mx, 0.5 * (mn + mx)

    def query_object_geometry(self, role: str, *, obs_height_m: float | None = None) -> dict:
        """Read-only semantic object geometry: world/obs center, AABB extents, and principal axis."""
        self.sync()
        gid = self.resolve_geom(role)
        bid = int(self.model.geom_bodyid[gid])
        mn, mx, center = self._body_aabb_world(bid)
        half = 0.5 * (mx - mn)
        rot = self.data.xmat[bid].reshape(3, 3)
        longest_col = int(np.argmax(half))
        principal_world = rot[:, longest_col]
        obs_xyz = self.world_to_obs(center, obs_height_m=obs_height_m)
        dist_xy = float(math.hypot(obs_xyz[0], obs_xyz[1]))
        bearing_deg = math.degrees(math.atan2(obs_xyz[1], obs_xyz[0]))
        return {
            "role": role,
            "geom_id": gid,
            "body_id": bid,
            "body_name": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or "",
            "center_world": center.tolist(),
            "center_obs": obs_xyz.tolist(),
            "aabb_min_world": mn.tolist(),
            "aabb_max_world": mx.tolist(),
            "half_extents": half.tolist(),
            "z_min": float(mn[2]),
            "z_max": float(mx[2]),
            "principal_axis_world": principal_world.tolist(),
            "dist_xy_m": round(dist_xy, 4),
            "bearing_deg": round(bearing_deg, 2),
        }

    def query_articulated(self, role_or_joint: str | None = None, *, obs_height_m: float | None = None) -> dict:
        """Read-only articulated drawer/cabinet/door joint state, axis, limits, and front handle estimate."""
        self.sync()
        art = self.targets.get("articulated") or {}
        jname = role_or_joint if (role_or_joint and mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, role_or_joint) >= 0) else art.get("joint")
        if not jname:
            raise KeyError(f"no articulated joint found for {role_or_joint!r}")
        jid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname))
        jtype = "slide" if int(self.model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_SLIDE) else "hinge"
        qadr = int(self.model.jnt_qposadr[jid])
        q = float(self.data.qpos[qadr])
        lo, hi = float(self.model.jnt_range[jid, 0]), float(self.model.jnt_range[jid, 1])
        span = max(abs(hi - lo), 1e-6)
        open_frac = (q - lo) / span
        bid = int(self.model.jnt_bodyid[jid])
        anchor_world = self.data.xanchor[jid].copy()
        axis_world = self.data.xaxis[jid].copy()
        axis_norm = float(np.linalg.norm(axis_world))
        if axis_norm > 1e-6:
            axis_world /= axis_norm
        mn, mx, center = self._body_aabb_world(bid)
        half = 0.5 * (mx - mn)
        # Check for an explicit child handle body (all iTHOR drawers/cabinets attach the handle as a child body _1_2_0)
        child_handle_pts = []
        for cb in range(self.model.nbody):
            if int(self.model.body_parentid[cb]) == bid:
                for cg in range(self.model.ngeom):
                    if int(self.model.geom_bodyid[cg]) == cb and (self.model.geom_contype[cg] or self.model.geom_conaffinity[cg]):
                        child_handle_pts.append(self.data.geom_xpos[cg].copy())
        if jtype == "slide":
            # Pull direction is +axis_world (toward hi); front face lies along +axis_world from body center
            pull_dir = axis_world if hi >= lo else -axis_world
            if child_handle_pts:
                # Pick the child collision geom protruding farthest along pull_dir (the actual handle grip bar)
                handle_world = max(child_handle_pts, key=lambda pt: float(np.dot(pt - center, pull_dir)))
            else:
                proj = float(np.abs(pull_dir) @ half)
                handle_world = center + pull_dir * proj
        else:
            # Hinge door: prefer actual child handle bar if present, else outer edge farthest from hinge anchor
            if child_handle_pts:
                handle_world = max(child_handle_pts, key=lambda pt: float(np.linalg.norm((pt - anchor_world)[:2])))
            else:
                radial = center - anchor_world
                radial[2] = 0.0
                r_norm = float(np.linalg.norm(radial))
                if r_norm > 1e-4:
                    r_hat = radial / r_norm
                    handle_world = anchor_world + r_hat * min(0.45, max(0.18, r_norm * 1.55))
                    handle_world[2] = center[2]
                else:
                    handle_world = center.copy()
            pull_dir = np.cross(axis_world, handle_world - anchor_world)
            pn = float(np.linalg.norm(pull_dir))
            if pn > 1e-6:
                pull_dir /= pn
        obs_handle = self.world_to_obs(handle_world, obs_height_m=obs_height_m)
        gid = self.resolve_geom(art.get("category") or "drawer") if art else -1
        return {
            "joint": jname,
            "joint_id": jid,
            "type": jtype,
            "body_id": bid,
            "geom_id": gid,
            "qpos": round(q, 4),
            "range": [round(lo, 4), round(hi, 4)],
            "open_fraction": round(float(open_frac), 3),
            "anchor_world": anchor_world.tolist(),
            "axis_world": axis_world.tolist(),
            "pull_dir_world": pull_dir.tolist(),
            "center_world": center.tolist(),
            "handle_world": handle_world.tolist(),
            "handle_obs": obs_handle.tolist(),
            "half_extents": half.tolist(),
            "dist_xy_m": round(float(math.hypot(obs_handle[0], obs_handle[1])), 4),
            "bearing_deg": round(math.degrees(math.atan2(obs_handle[1], obs_handle[0])), 2),
        }

    def query_visibility(
        self,
        role: str,
        *,
        min_visible_px: float = 50.0,
        central_margin: float = 0.04,
        min_valid_depth_ratio: float = 0.25,
    ) -> dict:
        """Exact live 3D raycast visibility check in the current ego camera (matches Verifier v2)."""
        self.sync()
        gid = self.resolve_geom(role)
        torso_to_opt, fx, fy, width, height, min_depth = _camera_params(self.model, self.camera_profile)
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0

        t_world = np.eye(4)
        t_world[:3, :3] = self.data.xmat[self.torso_id].reshape(3, 3)
        t_world[:3, 3] = self.data.xpos[self.torso_id]
        cam_world = t_world @ torso_to_opt
        cam_origin = cam_world[:3, 3].copy()
        world_to_cam = np.linalg.inv(cam_world)

        half = _geom_half_extents(self.model, gid)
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
        g_rot = self.data.geom_xmat[gid].reshape(3, 3)
        g_pos = self.data.geom_xpos[gid]
        pts_world = (corners_local @ g_rot.T) + g_pos
        pts_cam = (pts_world @ world_to_cam[:3, :3].T) + world_to_cam[:3, 3]
        zs = pts_cam[:, 2]
        valid = (zs >= min_depth) & (zs <= 4.5)

        center_cam = (g_pos @ world_to_cam[:3, :3].T) + world_to_cam[:3, 3]
        yaw_err_deg = math.degrees(math.atan2(-center_cam[0], max(center_cam[2], 1e-3)))
        depth_m = float(center_cam[2])

        if not np.any(valid):
            return {
                "visible": False,
                "visible_px": 0.0,
                "unoccluded_ratio": 0.0,
                "valid_depth_ratio": 0.0,
                "depth_m": round(depth_m, 3),
                "yaw_err_deg": round(_wrap_deg(yaw_err_deg), 1),
                "u_norm": None,
                "v_norm": None,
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
        if not np.any(in_frame):
            u_c = float(fx * (center_cam[0] / max(center_cam[2], 1e-3)) + cx) / width
            v_c = float(fy * (center_cam[1] / max(center_cam[2], 1e-3)) + cy) / height
            return {
                "visible": False,
                "visible_px": 0.0,
                "unoccluded_ratio": 0.0,
                "valid_depth_ratio": round(float(np.mean(valid)), 3),
                "depth_m": round(depth_m, 3),
                "yaw_err_deg": round(_wrap_deg(yaw_err_deg), 1),
                "u_norm": round(u_c, 3),
                "v_norm": round(v_c, 3),
            }

        geom_hit = np.zeros(1, dtype=np.int32)
        unoccluded = np.zeros(len(pts_world), dtype=bool)
        valid_target_gids = set(resolve_target_geoms(self.model, gid, self.targets, role))
        for pi in np.where(in_frame)[0]:
            vec = pts_world[pi] - cam_origin
            dist = float(np.linalg.norm(vec))
            if dist < 1e-4:
                continue
            hit_dist = mujoco.mj_ray(self.model, self.data, cam_origin, vec / dist, None, 1, int(self.torso_id), geom_hit)
            hit_g = int(geom_hit[0])
            if (hit_g in valid_target_gids) or (hit_dist < 0) or (hit_dist >= dist - 0.025):
                unoccluded[pi] = True

        n_unocc = int(np.sum(unoccluded))
        unocc_ratio = n_unocc / max(1, int(np.sum(in_frame)))
        depth_ratio = float(np.mean(valid))
        if n_unocc == 0:
            est_px = 0.0
            u_norm = v_norm = None
        else:
            u_vis = np.clip(us[unoccluded], 0, width)
            v_vis = np.clip(vs[unoccluded], 0, height)
            if n_unocc == 1:
                r_px = fx * float(np.mean(half)) / float(zs[unoccluded][0])
                est_px = float(np.pi * r_px * r_px * unocc_ratio)
            else:
                est_px = max(1.0, float(u_vis.max() - u_vis.min())) * max(1.0, float(v_vis.max() - v_vis.min())) * unocc_ratio
            u_norm = float(np.mean(u_vis)) / width
            v_norm = float(np.mean(v_vis)) / height

        visible = bool(est_px >= min_visible_px and depth_ratio >= min_valid_depth_ratio and unocc_ratio > 0.0)
        return {
            "visible": visible,
            "visible_px": round(float(est_px), 1),
            "unoccluded_ratio": round(float(unocc_ratio), 3),
            "valid_depth_ratio": round(float(depth_ratio), 3),
            "depth_m": round(depth_m, 3),
            "yaw_err_deg": round(_wrap_deg(yaw_err_deg), 1),
            "u_norm": round(u_norm, 3) if u_norm is not None else None,
            "v_norm": round(v_norm, 3) if v_norm is not None else None,
        }

    def query_landmark_visibility(self, role: str, *, mode: str = "target", **kwargs) -> dict:
        """Check ego-camera visibility of ``role`` (or its ``support_footprint``) with cached support column geoms."""
        self.sync()
        gid = self.resolve_geom(role)
        target_geom_set = set(resolve_target_geoms(self.model, gid, self.targets, role))
        col_gids = None
        if mode == "support_footprint":
            col_gids = self._support_col_cache.get(gid)
            if col_gids is None:
                tpos = np.mean([self.data.geom_xpos[g] for g in sorted(target_geom_set)], axis=0)
                col_gids = support_column_geoms(self.model, self.data, tpos, exclude_gids=target_geom_set)
                self._support_col_cache[gid] = col_gids
        return check_landmark_visibility(
            self.model,
            self.data,
            gid,
            target_geom_set,
            self.camera_profile,
            mode=mode,
            col_gids_cache=col_gids,
            **kwargs,
        )

    def query_contact(self, role: str, side: str | None = None) -> float:
        """Minimum distance (m) from allowed effector geoms to all semantic collision geoms of ``role``."""
        self.sync()
        gid = self.resolve_geom(role)
        target_gids = resolve_target_geoms(self.model, gid, self.targets, role, collision_only=True)
        sides = (side,) if side in SIDES else SIDES
        gids = [g for s in sides for g in self._allowed_geoms.get(s, ())]
        if not gids or not target_gids:
            return float("inf")
        return float(
            min(
                mujoco.mj_geomDistance(self.model, self.data, tg, g, 0.5, None)
                for tg in target_gids
                for g in gids
            )
        )

    def check_benchmark_terminal(self) -> dict | None:
        """Read private LocoManiLab terminal status (only used to stop episode cleanly when terminal)."""
        p = self.sim_dir / "benchmark_result.json"
        if p.is_file():
            try:
                return json.loads(p.read_text())
            except Exception:
                return None
        return None
