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


def _configure_ego_camera(model: mujoco.MjModel, camera_profile: str) -> tuple[int, int]:
    cid = model.camera("ego").id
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
    actions_joint = []
    actions_wbc = []
    active_flags = []
    timestamps = []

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
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        for out_i, idx in enumerate(sample_idx):
            q = qpos_log[idx]
            qv = qvel_log[idx] if qvel_log is not None else np.zeros(model.nv)
            t_cur = float(times[idx])
            data.qpos[:] = q
            data.qvel[:] = qv
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera="ego")
            rgb = renderer.render()
            ffmpeg.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())

            hand_q = _hand_qpos_vector(model, q, hand)
            root_pos = q[root_q : root_q + 3]
            root_quat = q[root_q + 3 : root_q + 7]
            obs_state = np.concatenate(
                [
                    q[root_q : root_q + 7].astype(np.float32),
                    q[qadr].astype(np.float32),
                    qv[vadr].astype(np.float32),
                    hand_q,
                ]
            )
            states.append(obs_state)

            f_state = _finger_state_at(timeline, t_cur)
            hand_cmd = _hand_motor_vector(hand, f_state)
            next_idx = sample_idx[min(out_i + 1, n_out - 1)]
            body_cmd = (
                targets_log[idx].astype(np.float32)
                if targets_log is not None and targets_log.shape[1] == len(JOINTS)
                else qpos_log[next_idx, qadr].astype(np.float32)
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
            next_root_pos = qpos_log[next_idx, root_q : root_q + 3]
            next_root_quat = qpos_log[next_idx, root_q + 3 : root_q + 7]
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
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "num_frames": n_out,
        "complete_coverage": bool(complete),
        "dead_time_ratio": round(dead_ratio, 4),
        "max_sync_error_ms": round(float(sync_err_ms.max()) if len(sync_err_ms) else 0.0, 2),
        "states": np.stack(states, axis=0),
        "actions_joint": np.stack(actions_joint, axis=0),
        "actions_wbc": np.stack(actions_wbc, axis=0),
        "active_motion": np.asarray(active_flags, dtype=bool),
        "timestamps": np.asarray(timestamps, dtype=np.float32),
        "video_path": str(video_path),
    }
