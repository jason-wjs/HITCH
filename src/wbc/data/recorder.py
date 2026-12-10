"""20 Hz synchronized sensorimotor stream extractor with active-motion dead-time excision.

Deterministically extracts aligned RGB frames, proprioception, and dual-level actions (joint + WBC/EE)
from a completed simulator directory (`scene.xml`, `physics_*.npz`, `fingers.jsonl`) at exact 20 Hz.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from wbc.core.layout import JOINTS, SIDES
from wbc.link.fingers import STATES as FINGER_STATES
from wbc.robot import eye as head
from wbc.robot.hands import HANDS, current_hand
from wbc.robot.model import body_joint_addresses
from wbc_link_server.scenes.success import physics_log

TARGET_FPS = 20
MAX_HAND_MOTORS = 14  # up to 2 * 7 Dex3 joints (2 * 6 Revo2 active motors padded cleanly to 14)
PRIMITIVE_TO_ID = {name: i for i, name in enumerate(FINGER_STATES)}
STATE_DIM = 79  # 3 projected_gravity + 1 pelvis_z + 3 gyro_body + 29 body_q + 29 body_dq + 14 hand_q
REF_ACTION_DIM = 49  # 2 dxy_local + 1 dyaw + 1 root_z + 2 root_rp + 29 body_q + 14 hand_cmd


def ego_proprio_state(
    q: np.ndarray,
    qv: np.ndarray | None,
    root_q: int,
    root_v: int,
    qadr: np.ndarray,
    vadr: np.ndarray,
    hand_q: np.ndarray,
) -> np.ndarray:
    """79-D planar-invariant ego-centric proprioception with ZERO world (x, y, yaw) leakage.

    Layout:
      [0:3]   projected_gravity in pelvis body frame (onboard IMU)
      [3:4]   pelvis_z world height above flat floor (planar XY/yaw-invariant; replace with stance-foot FK on uneven terrain)
      [4:7]   root angular velocity in pelvis body frame (onboard IMU gyro)
      [7:36]  29 canonical body joint positions (rad)
      [36:65] 29 canonical body joint velocities (rad/s)
      [65:79] 14 hand joint positions (rad, padded)
    """
    root_pos = q[root_q : root_q + 3]
    root_quat = q[root_q + 3 : root_q + 7]
    pelvis_rot = Rotation.from_quat(root_quat, scalar_first=True)
    proj_grav = pelvis_rot.inv().apply(np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)
    pelvis_z = np.array([float(root_pos[2])], dtype=np.float32)
    gyro = (
        qv[root_v + 3 : root_v + 6].astype(np.float32)
        if qv is not None and len(qv) >= root_v + 6
        else np.zeros(3, dtype=np.float32)
    )
    body_dq = (
        qv[vadr].astype(np.float32)
        if qv is not None
        else np.zeros(len(qadr), dtype=np.float32)
    )
    return np.concatenate(
        [
            proj_grav,
            pelvis_z,
            gyro,
            q[qadr].astype(np.float32),
            body_dq,
            np.asarray(hand_q, dtype=np.float32),
        ]
    )


def apply_hand_motor_vector(model: mujoco.MjModel, data: mujoco.MjData, hand, vec: np.ndarray) -> None:
    """Apply a 14-D ``hand_cmd`` motor vector directly to the active hand actuators (mirroring ``_hand_motor_vector``)."""
    if hand.grip is None:
        return
    joints = list(hand.hold.keys())[:7]
    idx = 0
    for side in SIDES:
        for j in joints:
            if idx >= MAX_HAND_MOTORS or idx >= len(vec):
                break
            act_base = f"{side}_{j.removesuffix('_joint')}"
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot0_{act_base}")
            if aid < 0:
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_base)
            if aid >= 0:
                lo, hi = model.actuator_ctrlrange[aid]
                val = float(vec[idx])
                if hi > lo:
                    val = float(np.clip(val, lo, hi))
                data.ctrl[aid] = val
            idx += 1


def encode_ref_action(
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    next_root_pos: np.ndarray,
    next_root_quat: np.ndarray,
    next_body_q: np.ndarray,
    hand_cmd: np.ndarray,
) -> np.ndarray:
    """Encode one 20 Hz ego-centric 49-D whole-body reference step for S1 -> S0 (HEFT 50 Hz)."""
    pelvis_rot = Rotation.from_quat(root_quat, scalar_first=True)
    yaw = float(pelvis_rot.as_euler("xyz")[2])
    c, s = np.cos(-yaw), np.sin(-yaw)
    dxy_w = next_root_pos[:2] - root_pos[:2]
    dxy_local = np.array([c * dxy_w[0] - s * dxy_w[1], s * dxy_w[0] + c * dxy_w[1]], dtype=np.float32)

    next_rot = Rotation.from_quat(next_root_quat, scalar_first=True)
    roll_next, pitch_next, yaw_next = next_rot.as_euler("xyz")
    dyaw = float(np.arctan2(np.sin(yaw_next - yaw), np.cos(yaw_next - yaw)))
    return np.concatenate(
        [
            dxy_local,
            np.array([dyaw, float(next_root_pos[2]), float(roll_next), float(pitch_next)], dtype=np.float32),
            np.asarray(next_body_q, dtype=np.float32),
            np.asarray(hand_cmd, dtype=np.float32),
        ]
    )


def decode_ref_chunk(
    chunk: np.ndarray,
    cur_root_pos: np.ndarray,
    cur_root_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate an ``[H, 49]`` ego-centric 20 Hz action chunk from current pelvis pose into world reference frames.

    Returns ``(ref_pos [H, 3], ref_quat [H, 4] wxyz, ref_body_q [H, 29], hand_cmds [H, 14])``.
    """
    arr = np.asarray(chunk, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    h = arr.shape[0]
    ref_pos = np.zeros((h, 3), dtype=np.float64)
    ref_quat = np.zeros((h, 4), dtype=np.float64)
    ref_body_q = arr[:, 6:35].copy()
    hand_cmds = arr[:, 35:49].copy()

    x, y = float(cur_root_pos[0]), float(cur_root_pos[1])
    yaw = float(Rotation.from_quat(cur_root_quat, scalar_first=True).as_euler("xyz")[2])
    for i in range(h):
        dx_l, dy_l = float(arr[i, 0]), float(arr[i, 1])
        c, s = np.cos(yaw), np.sin(yaw)
        x += c * dx_l - s * dy_l
        y += s * dx_l + c * dy_l
        yaw = float(np.arctan2(np.sin(yaw + float(arr[i, 2])), np.cos(yaw + float(arr[i, 2]))))
        z = float(arr[i, 3])
        roll, pitch = float(arr[i, 4]), float(arr[i, 5])
        ref_pos[i] = [x, y, z]
        ref_quat[i] = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_quat(scalar_first=True)
    return ref_pos, ref_quat, ref_body_q, hand_cmds


def root_addresses(model: mujoco.MjModel) -> tuple[int, int]:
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


def _finger_timeline(sim_dir: Path) -> list[tuple[float, dict[str, str]]]:
    events: list[tuple[float, dict[str, str]]] = [(0.0, {"left": "open", "right": "open"})]
    path = sim_dir / "fingers.jsonl"
    if not path.is_file():
        return events
    cur = {"left": "open", "right": "open"}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        t = float(row.get("time", 0.0))
        for side in SIDES:
            if side in row:
                cur[side] = str(row[side])
        events.append((t, dict(cur)))
    return events


def _finger_state_at(timeline: list[tuple[float, dict[str, str]]], t: float) -> dict[str, str]:
    state = timeline[0][1]
    for et, st in timeline:
        if et <= t + 1e-6:
            state = st
        else:
            break
    return state


def _hand_motor_vector(hand, state_by_side: dict[str, str]) -> np.ndarray:
    vec = np.zeros(MAX_HAND_MOTORS, dtype=np.float32)
    if hand.grip is None:
        return vec
    joints = list(hand.hold.keys())[:7]
    idx = 0
    for side in SIDES:
        st = state_by_side.get(side, "open")
        for j in joints:
            if idx < MAX_HAND_MOTORS:
                vec[idx] = float(hand.finger_target(side, j, st))
                idx += 1
    return vec


def _hand_qpos_vector(model: mujoco.MjModel, qpos_row: np.ndarray, hand) -> np.ndarray:
    vec = np.zeros(MAX_HAND_MOTORS, dtype=np.float32)
    joints = list(hand.hold.keys())[:7]
    idx = 0
    for side in SIDES:
        for j in joints:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{j}")
            if jid < 0:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot0_{side}_{j}")
            if jid >= 0 and idx < MAX_HAND_MOTORS:
                vec[idx] = float(qpos_row[int(model.jnt_qposadr[jid])])
            idx += 1
    return vec


def _ego_camera_name(model: mujoco.MjModel) -> str:
    for name in ("ego", "robot0_ego"):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name) >= 0:
            return name
    return "ego"


def _configure_ego_camera(model: mujoco.MjModel, camera_profile: str) -> tuple[int, int]:
    cid = model.camera(_ego_camera_name(model)).id
    if camera_profile == "zed_mini":
        pos, rot = head.zed_mini_mujoco_in_torso()
        model.cam_pos[cid] = pos
        model.cam_quat[cid] = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        model.cam_fovy[cid] = head.ZED_MINI_FOVY_DEG
        w, h = head.ZED_MINI_WIDTH, head.ZED_MINI_HEIGHT
    elif camera_profile == "d435":
        pos, rot = head.d435_mujoco_in_torso()
        model.cam_pos[cid] = pos
        model.cam_quat[cid] = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        model.cam_fovy[cid] = head.D435_FOVY_DEG
        w, h = head.D435_WIDTH, head.D435_HEIGHT
    else:
        w, h = head.WIDTH, head.HEIGHT
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), w)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), h)
    return w, h


def _active_motion_mask(
    qpos: np.ndarray,
    qvel: np.ndarray | None,
    times: np.ndarray,
    timeline: list[tuple[float, dict[str, str]]],
    qadr: np.ndarray,
    vadr: np.ndarray,
    root_q: int = 0,
    root_v: int = 0,
) -> np.ndarray:
    """Boolean mask marking physically active motion windows (excising static LLM deliberation stalls)."""
    n = len(times)
    if n <= 2:
        return np.ones(n, dtype=bool)
    if qvel is not None:
        j_speed = np.max(np.abs(qvel[:, vadr]), axis=1)
        r_speed = np.linalg.norm(qvel[:, root_v : root_v + 3], axis=1)
        r_ang = np.linalg.norm(qvel[:, root_v + 3 : root_v + 6], axis=1)
    else:
        dt = np.maximum(np.diff(times), 1e-4)
        j_speed = np.r_[0.0, np.max(np.abs(np.diff(qpos[:, qadr], axis=0)) / dt[:, None], axis=1)]
        r_speed = np.r_[0.0, np.linalg.norm(np.diff(qpos[:, root_q : root_q + 3], axis=0) / dt[:, None], axis=1)]
        r_ang = np.zeros(n)

    moving = (j_speed > 0.04) | (r_speed > 0.015) | (r_ang > 0.05)
    # Keep short windows around finger state transitions (0.4 s)
    for et, _ in timeline[1:]:
        moving |= np.abs(times - et) <= 0.4
    # Bridge brief pauses <= 0.25 s inside continuous motion; excise longer static stalls
    active = moving.copy()
    max_gap_s = 0.25
    in_idle = False
    idle_start = 0
    for i in range(n):
        if not active[i]:
            if not in_idle:
                in_idle = True
                idle_start = i
        else:
            if in_idle:
                if times[i] - times[idle_start] <= max_gap_s and idle_start > 0:
                    active[idle_start:i] = True
                in_idle = False
    if not np.any(active):
        active[:] = True
    return active


def extract_episode_stream(
    sim_dir: Path,
    video_path: Path,
    *,
    hand_name: str | None = None,
    camera_profile: str = "zed_mini",
    fps: int = TARGET_FPS,
    segment: tuple[int, int] | None = None,
    excise_dead_time: bool = True,
    visual_dr_seed: int | None = None,
) -> dict:
    """Extract a synchronized 20 Hz trajectory + H.264 MP4 video from ``sim_dir``."""
    sim_dir = Path(sim_dir)
    qpos_log, qvel_log, times, complete = physics_log(sim_dir)
    # Also load target arrays from physics_*.npz
    target_chunks = []
    for p in sorted(sim_dir.glob("physics_*.npz")):
        with np.load(p, allow_pickle=False) as ch:
            if "target" in ch:
                target_chunks.append(ch["target"])
    targets_log = np.concatenate(target_chunks) if target_chunks else None

    model = mujoco.MjModel.from_xml_path(str(sim_dir / "scene.xml"))
    data = mujoco.MjData(model)
    hand = HANDS.get(hand_name or current_hand().name, current_hand())
    root_q, root_v = root_addresses(model)
    try:
        qadr, vadr = body_joint_addresses(model)
    except KeyError:
        jids = [model.joint("robot0_" + name).id for name in JOINTS]
        qadr, vadr = model.jnt_qposadr[jids].copy(), model.jnt_dofadr[jids].copy()
    width, height = _configure_ego_camera(model, camera_profile)
    if visual_dr_seed is not None and model.nlight > 0:
        rng = np.random.default_rng(int(visual_dr_seed))
        scale = rng.uniform(0.85, 1.15, size=(model.nlight, 3)).astype(model.light_diffuse.dtype)
        model.light_diffuse[:] = np.clip(model.light_diffuse * scale, 0.05, 1.0)
        amb_scale = rng.uniform(0.85, 1.15, size=(model.nlight, 3)).astype(model.light_ambient.dtype)
        model.light_ambient[:] = np.clip(model.light_ambient * amb_scale, 0.0, 1.0)

    if segment is not None:
        s0, s1 = max(0, segment[0]), min(len(qpos_log), segment[1])
        qpos_log = qpos_log[s0:s1]
        qvel_log = qvel_log[s0:s1] if qvel_log is not None else None
        times = times[s0:s1]
        if targets_log is not None:
            targets_log = targets_log[s0:s1]

    timeline = _finger_timeline(sim_dir)
    active_full = _active_motion_mask(qpos_log, qvel_log, times, timeline, qadr, vadr, root_q=root_q, root_v=root_v)

    # Sample at exact target fps grid (1 / fps)
    t_grid = np.arange(float(times[0]), float(times[-1]) + 1e-9, 1.0 / fps)
    raw_indices = np.searchsorted(times, t_grid)
    raw_indices = np.clip(raw_indices, 0, len(times) - 1)
    # Pick closest frame between raw_indices and raw_indices-1
    prev_indices = np.clip(raw_indices - 1, 0, len(times) - 1)
    choose_prev = np.abs(times[prev_indices] - t_grid) < np.abs(times[raw_indices] - t_grid)
    sample_idx = np.where(choose_prev, prev_indices, raw_indices)
    sync_err_ms = np.abs(times[sample_idx] - t_grid) * 1000.0

    # Keep only active-motion frames when excise_dead_time=True
    if excise_dead_time:
        keep = active_full[sample_idx]
        if np.any(keep):
            sample_idx = sample_idx[keep]
            sync_err_ms = sync_err_ms[keep]

    # Deduplicate consecutive identical raw indices (can happen if physics log shorter than grid)
    if len(sample_idx) > 1:
        uniq = np.r_[True, sample_idx[1:] != sample_idx[:-1]]
        sample_idx = sample_idx[uniq]
        sync_err_ms = sync_err_ms[uniq]

    n_out = len(sample_idx)
    left_palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
    if left_palm_id < 0:
        left_palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "robot0_left_palm")
    right_palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
    if right_palm_id < 0:
        right_palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "robot0_right_palm")

    states = []
    actions_ref = []
    actions_joint = []
    actions_wbc = []
    active_flags = []
    timestamps = []
    img_sum = np.zeros(3, dtype=np.float64)
    img_sq_sum = np.zeros(3, dtype=np.float64)
    img_min = np.ones(3, dtype=np.float64)
    img_max = np.zeros(3, dtype=np.float64)
    img_pixels = 0

    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            str(video_path),
        ],
        stdin=subprocess.PIPE,
    )
    ego_cam = _ego_camera_name(model)
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        for out_i, idx in enumerate(sample_idx):
            q = qpos_log[idx]
            qv = qvel_log[idx] if qvel_log is not None else np.zeros(model.nv)
            t_cur = float(times[idx])
            data.qpos[:] = q
            data.qvel[:] = qv
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera=ego_cam)
            rgb = renderer.render()
            ffmpeg.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
            rgb_f = rgb.astype(np.float64) / 255.0
            img_sum += rgb_f.sum(axis=(0, 1))
            img_sq_sum += (rgb_f * rgb_f).sum(axis=(0, 1))
            img_min = np.minimum(img_min, rgb_f.min(axis=(0, 1)))
            img_max = np.maximum(img_max, rgb_f.max(axis=(0, 1)))
            img_pixels += rgb.shape[0] * rgb.shape[1]

            hand_q = _hand_qpos_vector(model, q, hand)
            root_pos = q[root_q : root_q + 3]
            root_quat = q[root_q + 3 : root_q + 7]
            obs_state = ego_proprio_state(q, qv, root_q, root_v, qadr, vadr, hand_q)
            states.append(obs_state)

            f_state = _finger_state_at(timeline, t_cur)
            hand_cmd = _hand_motor_vector(hand, f_state)
            next_idx = sample_idx[min(out_i + 1, n_out - 1)]
            next_root_pos = qpos_log[next_idx, root_q : root_q + 3]
            next_root_quat = qpos_log[next_idx, root_q + 3 : root_q + 7]
            next_body_q = qpos_log[next_idx, qadr].astype(np.float32)
            actions_ref.append(
                encode_ref_action(root_pos, root_quat, next_root_pos, next_root_quat, next_body_q, hand_cmd)
            )
            body_cmd = (
                targets_log[idx].astype(np.float32)
                if targets_log is not None and targets_log.shape[1] == len(JOINTS)
                else next_body_q
            )
            actions_joint.append(np.concatenate([body_cmd, hand_cmd]))

            # Compute compact 14-D WBC/EE action target from next frame kinematics
            data_next = mujoco.MjData(model)
            data_next.qpos[:] = qpos_log[next_idx]
            mujoco.mj_kinematics(model, data_next)
            pelvis_rot = Rotation.from_quat(root_quat, scalar_first=True)
            yaw = pelvis_rot.as_euler("xyz")[2]
            r_inv = Rotation.from_euler("z", -yaw).as_matrix()
            dt_step = max(float(times[next_idx] - t_cur), 1.0 / fps)
            dpos_local = r_inv @ (next_root_pos - root_pos) / dt_step
            yaw_next = Rotation.from_quat(next_root_quat, scalar_first=True).as_euler("xyz")[2]
            dyaw = float(np.arctan2(np.sin(yaw_next - yaw), np.cos(yaw_next - yaw))) / dt_step
            lp = r_inv @ (data_next.site_xpos[left_palm_id] - root_pos) if left_palm_id >= 0 else np.zeros(3)
            rp = r_inv @ (data_next.site_xpos[right_palm_id] - root_pos) if right_palm_id >= 0 else np.zeros(3)
            waist_yaw = float(qpos_log[next_idx, qadr[12]])
            waist_pitch = float(qpos_log[next_idx, qadr[14]])
            wbc_vec = np.array(
                [
                    float(next_root_pos[2]),
                    waist_pitch,
                    waist_yaw,
                    float(dpos_local[0]),
                    float(dpos_local[1]),
                    dyaw,
                    float(lp[0]),
                    float(lp[1]),
                    float(lp[2]),
                    float(rp[0]),
                    float(rp[1]),
                    float(rp[2]),
                    float(PRIMITIVE_TO_ID.get(f_state["left"], 0)),
                    float(PRIMITIVE_TO_ID.get(f_state["right"], 0)),
                ],
                dtype=np.float32,
            )
            actions_wbc.append(wbc_vec)
            active_flags.append(bool(active_full[idx]))
            timestamps.append(round(out_i / float(fps), 4))
    finally:
        renderer.close()
        if ffmpeg.stdin:
            ffmpeg.stdin.close()
        ret = ffmpeg.wait(timeout=30)
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret} writing {video_path}")

    dead_ratio = float(1.0 - np.mean(active_flags)) if active_flags else 0.0
    if img_pixels > 0:
        im_mean = img_sum / img_pixels
        im_std = np.sqrt(np.maximum(img_sq_sum / img_pixels - im_mean * im_mean, 1e-12))
    else:
        im_mean = np.array([0.5, 0.5, 0.5])
        im_std = np.array([0.25, 0.25, 0.25])
    image_stats = {
        "min": img_min.reshape(3, 1, 1).tolist(),
        "max": img_max.reshape(3, 1, 1).tolist(),
        "mean": im_mean.reshape(3, 1, 1).tolist(),
        "std": im_std.reshape(3, 1, 1).tolist(),
        "count": [int(n_out)],
    }
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "num_frames": n_out,
        "complete_coverage": bool(complete),
        "dead_time_ratio": round(dead_ratio, 4),
        "max_sync_error_ms": round(float(sync_err_ms.max()) if len(sync_err_ms) else 0.0, 2),
        "states": np.stack(states, axis=0),
        "actions_ref": np.stack(actions_ref, axis=0),
        "actions_joint": np.stack(actions_joint, axis=0),
        "actions_wbc": np.stack(actions_wbc, axis=0),
        "active_motion": np.asarray(active_flags, dtype=bool),
        "timestamps": np.asarray(timestamps, dtype=np.float32),
        "image_stats": image_stats,
        "video_path": str(video_path),
    }
