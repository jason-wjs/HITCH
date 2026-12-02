"""The success checks of ``tabletop_pick``, ``box_carry`` and ``box_lift``, on a simulator directory after its
simulator has stopped (the physics log is complete then):

  python -m wbc_link_server.scenes.success SIM_DIR      # the session's ``sim`` directory; prints the result as JSON

It replays the recorded states' kinematics, without contacts:
- pick: the named object ends at least LIFT above where it started;
- place: the object was at least LIFT above its start at some moment and ends over its destination (MARGIN around
  the outline): in a bin or bucket low enough to be below the rim if it stood upright (it may lie tilted), on a mat
  at its resting height;
- box_carry: lifted, then resting on the table with both hands/forearms released clear of the oriented box;
- box_lift: the oriented box's lowest corner stays at least LIFT clear of its support, with the robot upright,
  for ``hold_seconds`` of sim time continuously through the final frame;
in every case the robot ends upright. Every result also has the run's hardware ``safety`` metrics (SAFETY) and
``gate_passed``: success with complete physics coverage and the safety gate passed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from wbc.core.layout import FPS, JOINTS  # physics_*.npz holds one row per control frame (sim_bridge.step), at FPS

LIFT = 0.03  # m above the start / support: lifted
MARGIN = 0.02  # m around the destination's outline, and around the height of an object resting on a mat
UPRIGHT = 0.45  # m: the pelvis of a standing robot is above this
MAX_GAP_S = 0.1  # s between recorded frames: more (a dropped log chunk) breaks continuity
JITTER_HZ = 3.0  # joint motion above this is jitter (hf_jitter_deg: the largest joint's RMS of it)
MIN_JITTER_FRAMES = 15  # >= sosfiltfilt default padlen (3 * (2*sections + 1) = 15 for 2nd-order butterworth)
# Hardware-safety gate over the whole recorded run. Allows legitimate deep crouches (pelvis down to 0.35 m and
# torso/pelvis pitch up to 25 deg while picking up low boxes) while rejecting falls, spins, and controller jitter.
SAFETY = {
    "max_abs_roll_deg": 10.0,
    "max_abs_pitch_deg": 25.0,
    "max_gyro_deg_s": 150.0,
    "min_pelvis_z_m": 0.35,
    "hf_jitter_deg": 1.5,
}


def states(directory: Path):
    """The recorded simulator states (qpos per control frame), in order."""
    for path in sorted(directory.glob("physics_*.npz")):
        with np.load(path, allow_pickle=False) as chunk:
            yield from chunk["qpos"]


def physics_log(directory: Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, bool]:
    """The whole physics log: qpos, qvel (None without it), sim time, and whether coverage is complete."""
    chunks = []
    for path in sorted(directory.glob("physics_*.npz")):
        with np.load(path, allow_pickle=False) as chunk:
            chunks.append({key: chunk[key] for key in ("qpos", "qvel", "time") if key in chunk})
    if not chunks:
        raise ValueError(f"no recorded physics in {directory} (is the simulator still running?)")
    qpos = np.concatenate([c["qpos"] for c in chunks])
    qvel = np.concatenate([c["qvel"] for c in chunks]) if all("qvel" in c for c in chunks) else None
    has_time = all("time" in c for c in chunks)
    time = np.concatenate([c["time"] for c in chunks]) if has_time else np.arange(len(qpos)) / FPS
    complete = has_time and (len(time) < 2 or float(np.diff(time).max()) <= MAX_GAP_S)
    shutdown_path = directory / "shutdown.json"
    if shutdown_path.is_file():
        shutdown = json.loads(shutdown_path.read_text())
        if int(shutdown.get("dropped_log_frames", 0)) > 0:
            complete = False
        if "frames" in shutdown and int(shutdown["frames"]) != len(qpos):
            complete = False
    return qpos, qvel, time, complete


def _body_joint_qpos_indices(model: mujoco.MjModel | None, qpos_width: int) -> np.ndarray:
    """qpos column indices of the 29 G1 body joints (safe for Dex3 models that add finger joints)."""
    if model is not None:
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINTS]
        if all(jid >= 0 for jid in ids):
            return np.asarray([int(model.jnt_qposadr[jid]) for jid in ids], dtype=int)
    return np.arange(7, min(7 + len(JOINTS), qpos_width), dtype=int)


def _side_contact_geoms(model: mujoco.MjModel, side: str) -> list[int]:
    """Collision/contact geoms on a side's hand, wrist, or distal forearm."""
    prefix = f"{side}_"
    geoms = []
    for gid in range(model.ngeom):
        if model.geom_contype[gid] == 0 and model.geom_conaffinity[gid] == 0:
            continue
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
        if body_name.startswith(prefix) and any(part in body_name for part in ("hand", "wrist", "elbow")):
            geoms.append(gid)
    return geoms


def _hf_jitter(joints_deg: np.ndarray, time: np.ndarray) -> float | None:
    """Largest per-joint RMS above JITTER_HZ across contiguous recorded segments, or None if too short."""
    sos = butter(2, JITTER_HZ, "highpass", fs=FPS, output="sos")
    breaks = np.where(np.diff(time) > MAX_GAP_S)[0] + 1 if len(time) > 1 else np.array([], dtype=int)
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(joints_deg)]))
    sq_sum = np.zeros(joints_deg.shape[1], dtype=float)
    total = 0
    for s, e in zip(starts, ends):
        if e - s < MIN_JITTER_FRAMES:
            continue
        fast = sosfiltfilt(sos, joints_deg[s:e], axis=0)
        sq_sum += np.sum(fast**2, axis=0)
        total += e - s
    if total == 0:
        return None
    return float(np.sqrt(sq_sum / total).max())


def safety(
    qpos: np.ndarray,
    qvel: np.ndarray | None,
    time: np.ndarray,
    *,
    model: mujoco.MjModel | None = None,
    complete_coverage: bool = True,
) -> dict:
    """Hardware-safety metrics of a recorded run and whether all stay within SAFETY (see there)."""
    rotation = Rotation.from_quat(qpos[:, 3:7], scalar_first=True)
    roll, pitch = np.abs(rotation.as_euler("xyz", degrees=True)[:, :2]).T  # gravity-relative, any heading
    if qvel is not None:
        gyro = np.linalg.norm(qvel[:, 3:6], axis=1)  # body-frame angular velocity of the free joint
    else:
        dt = np.diff(time)
        valid = (dt > 0) & (dt <= MAX_GAP_S)
        turn = np.linalg.norm((rotation[:-1].inv() * rotation[1:]).as_rotvec(), axis=1)
        gyro = turn[valid] / dt[valid]
    joint_cols = _body_joint_qpos_indices(model, qpos.shape[1])
    jitter = _hf_jitter(np.degrees(qpos[:, joint_cols]), time)
    metrics = {
        "max_abs_roll_deg": float(roll.max()),
        "max_abs_pitch_deg": float(pitch.max()),
        "max_gyro_deg_s": float(np.degrees(gyro.max())) if len(gyro) else 0.0,
        "min_pelvis_z_m": float(qpos[:, 2].min()),
        "hf_jitter_deg": jitter,
        "complete_coverage": bool(complete_coverage),
    }
    passed = complete_coverage and jitter is not None and all(
        metrics[key] >= limit if key.startswith("min_") else metrics[key] <= limit for key, limit in SAFETY.items()
    )
    return {**metrics, "thresholds": dict(SAFETY), "safety_passed": bool(passed)}


def longest_hold(held: np.ndarray, time: np.ndarray) -> float:
    """The longest stretch of sim time (s) over which ``held`` is true at every recorded frame."""
    best, start = 0.0, None
    for i, now in enumerate(held):
        if not now:
            start = None
            continue
        if start is None or time[i] - time[i - 1] > MAX_GAP_S:
            start = i
        best = max(best, float(time[i] - time[start]))
    return best


def trailing_hold(held: np.ndarray, time: np.ndarray) -> float:
    """Continuous stretch of sim time (s) up to and including the final frame where ``held`` stays true."""
    if len(held) == 0 or not held[-1]:
        return 0.0
    start = len(held) - 1
    while start > 0 and held[start - 1] and (time[start] - time[start - 1] <= MAX_GAP_S):
        start -= 1
    return float(time[-1] - time[start])


def over(facts: dict, xy) -> bool:
    """Whether ``xy`` (world) is over the destination's inner outline, MARGIN around it."""
    d = np.asarray(xy) - np.asarray(facts["centre"])
    c, s = np.cos(facts["yaw"]), np.sin(facts["yaw"])
    local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    if facts["type"] in ("bucket", "disk"):
        return bool(np.linalg.norm(local) <= facts["inner_radius" if facts["type"] == "bucket" else "radius"] + MARGIN)
    return bool(np.all(np.abs(local) <= np.asarray(facts["inner_half" if facts["type"] == "bin" else "half"]) + MARGIN))


def check(directory: Path) -> dict:
    """The result for the simulator directory ``directory``: ``success`` and what it was decided on, the run's
    hardware ``safety`` and ``gate_passed`` (success with complete coverage and the safety gate passed)."""
    spec = json.loads((directory / "scene_spec.json").read_text())
    task = spec.get("task_spec")
    if task is None or ("destination" not in task and task.get("goal") != "box_lift"):
        raise ValueError(f"scene {spec.get('kind')!r} has no task this check knows")
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    item = model.geom(task["item"] + "_geom").id
    half_xyz = np.asarray(task.get("item_half_xyz", model.geom_size[item]), float)
    qpos_log, qvel_log, time, complete_coverage = physics_log(directory)
    heights = np.empty(len(qpos_log))
    lowest_z = np.empty(len(qpos_log))
    for i, qpos in enumerate(qpos_log):
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        heights[i] = data.geom_xpos[item, 2]
        rot_z = np.abs(data.geom_xmat[item].reshape(3, 3)[2])
        lowest_z[i] = heights[i] - float(rot_z @ half_xyz)
    centre = data.geom_xpos[item].copy()  # the final state
    rise = heights - heights[0]
    lift = float(rise.max())
    result = {
        "goal": task["goal"],
        "instruction": spec["task"]["instruction"],
        "upright": bool(data.qpos[2] >= UPRIGHT),
        "maximum_lift_m": lift,
        "final_lift_m": float(rise[-1]),
    }
    facts = task.get("destination")
    if facts is not None:  # where it ends against its destination
        resting = facts["base_z"] + facts["floor_z"] + task["item_height"] / 2  # its centre, resting in or on it
        result["over_destination"] = over(facts, centre[:2])
        result["height_above_resting_m"] = float(centre[2] - resting)
    if task["goal"] == "pick":
        done = result["final_lift_m"] >= LIFT
    elif task["goal"] == "box_lift":
        support_z = float(task["source"]["height"]) if "source" in task else float(lowest_z[0])
        bottom_clearance = lowest_z - support_z
        held = (bottom_clearance >= LIFT) & (rise >= LIFT) & (qpos_log[:, 2] >= UPRIGHT)
        result["final_bottom_clearance_m"] = float(bottom_clearance[-1])
        result["longest_hold_s"] = longest_hold(held, time)
        result["final_hold_s"] = trailing_hold(held, time)
        result["hold_seconds"] = float(task["hold_seconds"])
        done = result["final_hold_s"] >= result["hold_seconds"]
    elif task["goal"] == "box_carry":
        low = abs(result["height_above_resting_m"]) <= MARGIN + 0.005
        # Verify both hands/wrists/forearms released clear of the actual oriented box geom.
        hand_clearances = {}
        for side in ("left", "right"):
            geoms = _side_contact_geoms(model, side)
            if geoms:
                hand_clearances[side] = float(
                    min(mujoco.mj_geomDistance(model, data, item, gid, 1.0, None) for gid in geoms)
                )
        result["final_hand_clearance_m"] = hand_clearances
        result["hands_clear"] = bool(len(hand_clearances) == 2 and min(hand_clearances.values()) >= 0.03)
        done = lift >= LIFT and result["over_destination"] and low and result["hands_clear"]
    else:
        if facts["type"] in ("bin", "bucket"):  # inside it, however it lies
            result["below_rim"] = bool(centre[2] - task["item_height"] / 2 <= facts["base_z"] + facts["rim_z"])
            low = result["below_rim"]
        else:
            low = abs(result["height_above_resting_m"]) <= MARGIN
        done = lift >= LIFT and result["over_destination"] and low
    success = bool(done and result["upright"])
    gate = safety(qpos_log, qvel_log, time, model=model, complete_coverage=complete_coverage)
    return {"success": success, **result, "safety": gate, "gate_passed": bool(success and gate["safety_passed"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="simulator directory (scene_spec.json, scene.xml, physics_*.npz)")
    try:
        result = check(parser.parse_args().directory)
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
