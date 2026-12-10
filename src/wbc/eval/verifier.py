"""Embodiment-decoupled layered deterministic verifier (V0-V5 + V_vis).

Produces a structured ``verdict.json`` that independently gates:
- Track 1 (VLA / Visuomotor): V0 & V1 & V2 & V3 & V_vis (plus verified sub-skill segments)
- Track 2 (RUA / VLM Agent): V0 & V1 & V2 & V3 & V4 & V_vis & visual_only perception
- DPO negative/recovery pool: V0 & V_vis & (not passed_rua_sft)
"""

from __future__ import annotations

import json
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


def _evaluate_visibility(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos_log: np.ndarray,
    target_gid: int,
    sample_indices: list[int],
    camera_profile: str | None,
    policy: dict,
) -> dict:
    """V_vis: verify the target object was clearly inside the ego camera's active FOV and depth range."""
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    if torso_id < 0:
        torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_torso_link")
    torso_to_opt, fx, fy, width, height, min_depth = _camera_params(model, camera_profile)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    margin = float(policy.get("central_margin", 0.02))
    half = np.asarray(model.geom_size[target_gid], float)
    if model.geom_type[target_gid] == mujoco.mjtGeom.mjGEOM_SPHERE:
        half = np.array([half[0], half[0], half[0]])
    elif model.geom_type[target_gid] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        half = np.array([half[0], half[0], half[1]])
    elif np.linalg.norm(half) < 1e-4:
        half = np.array([0.04, 0.04, 0.04])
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
    geom_hit = np.zeros(1, dtype=np.int32)
    # Exclude robot's own torso/head body from blocking rays launched inside the head shell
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
            continue
        us = fx * (pts_cam[:, 0] / np.where(valid, zs, 1.0)) + cx
        vs = fy * (pts_cam[:, 1] / np.where(valid, zs, 1.0)) + cy
        in_x = valid & (us >= margin * width) & (us <= (1.0 - margin) * width)
        in_y = valid & (vs >= margin * height) & (vs <= (1.0 - margin) * height)
        in_frame = in_x & in_y
        if not np.any(in_frame):
            continue

        # 3D raycast occlusion test from actual camera origin to each in-frame target point
        unoccluded = np.zeros(len(pts_world), dtype=bool)
        for pi in np.where(in_frame)[0]:
            vec = pts_world[pi] - cam_origin
            dist = float(np.linalg.norm(vec))
            if dist < 1e-4:
                continue
            direction = vec / dist
            hit_dist = mujoco.mj_ray(model, data, cam_origin, direction, None, 1, body_exclude, geom_hit)
            if int(geom_hit[0]) == target_gid or (hit_dist < 0) or (hit_dist >= dist - 0.025):
                unoccluded[pi] = True

        n_in = int(np.sum(in_frame))
        n_unocc = int(np.sum(unoccluded))
        unocc_ratio = n_unocc / max(1, n_in)
        if n_unocc == 0:
            continue

        in_fov_frames += 1
        u_vis = np.clip(us[unoccluded], 0, width)
        v_vis = np.clip(vs[unoccluded], 0, height)
        # Estimate visible pixel footprint scaled by unoccluded ray ratio
        u_span = max(1.0, float(u_vis.max() - u_vis.min()))
        v_span = max(1.0, float(v_vis.max() - v_vis.min()))
        # If only a single point survived, estimate from apparent radius of target at depth
        if n_unocc == 1:
            r_px = fx * float(np.mean(half)) / float(zs[unoccluded][0])
            est_px = float(np.pi * r_px * r_px * unocc_ratio)
        else:
            est_px = u_span * v_span * unocc_ratio
        depth_ratio = float(np.mean(valid))
        if est_px > best_px:
            best_px = est_px
            best_depth_ratio = depth_ratio
            best_unoccluded_ratio = unocc_ratio
            best_frame = int(idx)

    min_px = float(policy.get("min_visible_px", 40))
    min_dr = float(policy.get("min_valid_depth_ratio", 0.25))
    passed = best_px >= min_px and best_depth_ratio >= min_dr and best_unoccluded_ratio > 0.0 and in_fov_frames > 0
    return {
        "passed": bool(passed),
        "camera_profile": camera_profile or "d455",
        "max_visible_px": round(float(best_px), 1),
        "valid_depth_ratio": round(float(best_depth_ratio), 3),
        "unoccluded_ratio": round(float(best_unoccluded_ratio), 3),
        "in_fov_frames": int(in_fov_frames),
        "best_frame": best_frame,
        "thresholds": {"min_visible_px": min_px, "min_valid_depth_ratio": min_dr},
    }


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

    target_name = spec.objects.get("target", "")
    target_gid = _resolve_target_geom(model, target_name)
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

    contact_stride = max(1, n // 400)  # dense enough (<=0.1s) while keeping verification <0.3s
    for i in range(n):
        data.qpos[:] = qpos_log[i]
        mujoco.mj_kinematics(model, data)
        if target_gid is not None:
            target_pos[i] = data.geom_xpos[target_gid]
            rot_z = np.abs(data.geom_xmat[target_gid].reshape(3, 3)[2])
            lowest_z[i] = target_pos[i, 2] - float(rot_z @ half_xyz)
            if (i % contact_stride == 0 or i == n - 1) and all_allowed:
                effector_dist[i] = min(
                    mujoco.mj_geomDistance(model, data, target_gid, gid, 0.25, None) for gid in all_allowed
                )
        for dname, dgid in distractor_gids.items():
            pos = data.geom_xpos[dgid].copy()
            if i == 0:
                distractor_start[dname] = pos
            else:
                shift = float(np.linalg.norm(pos - distractor_start[dname]))
                if shift > distractor_max_shift[dname]:
                    distractor_max_shift[dname] = shift

    # Forward-fill effector_dist for frames between strides
    if target_gid is not None and contact_stride > 1:
        last_val = effector_dist[0]
        for i in range(n):
            if np.isfinite(effector_dist[i]):
                last_val = effector_dist[i]
            else:
                effector_dist[i] = last_val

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

    # V_vis: Visual Observability & Camera Alignment Gate
    if target_gid is not None:
        # Check visibility up to first contact/lift (or entire run if no lift)
        lifted_idx = np.where((target_pos[:, 2] - target_pos[0, 2]) >= 0.015)[0]
        horizon = int(lifted_idx[0]) + 1 if len(lifted_idx) else n
        step = max(1, horizon // 25)
        samples = sorted(set(list(range(0, horizon, step)) + [horizon - 1]))
        v_vis = _evaluate_visibility(model, data, qpos_log, target_gid, samples, cam_id, spec.visibility_policy)
    else:
        v_vis = {"passed": True, "note": "target geom unresolved; visibility check skipped"}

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

    perception_mode = ep_meta.get("perception_mode", "visual_only")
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
        failures.append("v_vis:target_not_visible_in_ego_camera")
    if not v5["passed"]:
        failures.append("v5:robustness_failed")

    passed_vla = bool(v0["passed"] and v1["passed"] and v2["passed"] and v3["passed"] and v_vis["passed"] and v5["passed"])
    passed_rua_sft = bool(passed_vla and v4["passed"] and perception_mode == "visual_only")
    eligible_dpo_negative = bool(v0["passed"] and v_vis["passed"] and (not passed_rua_sft))

    return {
        "schema_version": 1,
        "task_id": spec.task_id,
        "lmc": spec.lmc,
        "hand": hand.name,
        "camera_profile": cam_id or "d455",
        "perception_mode": perception_mode,
        "v0_integrity": v0,
        "v1_goal": v1,
        "v2_process": v2,
        "v3_safety": v3,
        "v4_language": v4,
        "v5_robustness": v5,
        "v_vis": v_vis,
        "passed_vla": passed_vla,
        "passed_rua_sft": passed_rua_sft,
        "eligible_dpo_negative": eligible_dpo_negative,
        "verified_segments": verified_segments,
        "failure_reasons": failures,
    }
