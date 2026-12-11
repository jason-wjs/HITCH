"""Closed-loop 20 Hz S1 -> 50 Hz S0 (in-process HEFT ONNX) policy evaluator for LocoManiLab.

Runs inside the native benchmark interpreter (``data/locomanilab/.venv/bin/python``) with zero
subprocess/UDP overhead:
  - S1 (20 Hz): pluggable policy (``ReplayPolicy``, ``HttpChunkPolicy`` for ACT/GR00T, or custom callable)
    observes ZED Mini RGB + 79-D ego-centric proprioception (zero world XY/yaw) and emits a 49-D
    ego-centric whole-body reference action chunk ``[H, 49]``.
  - S0 (50 Hz): HITCH's exact ``TrackingPolicyRaw`` HEFT ONNX balance & motion-tracking controller
    tracks the integrated reference chunk and outputs torque-clipped PD targets to ``NativeTask``.

Every rollout writes standard HITCH simulator artifacts (``scene.xml``, ``physics_0000.npz``,
``fingers.jsonl``, ``shutdown.json``, ``benchmark_result.json``) so ``wbc.eval.verifier.verify``
and side-by-side MP4 renderers work unchanged.
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import io
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Protocol

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from wbc.core.jsonhttp import write_json_atomic
from wbc.core.layout import CANONICAL_TO_WIRE, FPS, WIRE_JOINTS, WIRE_TO_CANONICAL
from wbc.data.recorder import (
    TARGET_FPS,
    _configure_ego_camera,
    _ego_camera_name,
    _hand_qpos_vector,
    apply_hand_motor_vector,
    decode_ref_chunk,
    ego_proprio_state,
    extract_episode_stream,
)
from wbc.paths import CHECKPOINT, CONTROLLER
from wbc.robot.hands import HANDS
from wbc_link_server.benchmarks.native import NativeTask
from wbc_link_server.launch.policy import load_bundle


class ChunkPolicy(Protocol):
    def reset(self, instruction: str) -> None: ...

    def predict_chunk(
        self,
        rgb: np.ndarray,
        state: np.ndarray,
        instruction: str,
        step_idx: int,
    ) -> np.ndarray:
        """Return an ``[H, 49]`` float32 chunk of 20 Hz ego-centric reference actions."""
        ...


class ReplayPolicy:
    """Deterministic open-loop/closed-loop replay of a recorded 20 Hz ``action.ref`` stream (S1-1 smoke gate)."""

    def __init__(self, actions_ref: np.ndarray, *, chunk_size: int = 20):
        arr = np.asarray(actions_ref, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 49:
            raise ValueError(f"actions_ref must have shape [T, 49], got {arr.shape}")
        self.actions_ref = arr
        self.chunk_size = max(1, int(chunk_size))

    @classmethod
    def from_sim_dir(
        cls,
        sim_dir: Path,
        *,
        hand_name: str = "revo2",
        camera_profile: str = "zed_mini",
        fps: int = TARGET_FPS,
        excise_dead_time: bool = False,
        chunk_size: int = 20,
    ) -> ReplayPolicy:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            stream = extract_episode_stream(
                Path(sim_dir),
                Path(tmp) / "dummy.mp4",
                hand_name=hand_name,
                camera_profile=camera_profile,
                fps=fps,
                excise_dead_time=excise_dead_time,
            )
        return cls(stream["actions_ref"], chunk_size=chunk_size)

    @classmethod
    def from_parquet(cls, parquet_path: Path, *, chunk_size: int = 20) -> ReplayPolicy:
        import pyarrow.parquet as pq

        tbl = pq.read_table(parquet_path)
        col = "action.ref" if "action.ref" in tbl.column_names else "action"
        arr = np.asarray(tbl[col].to_pylist(), dtype=np.float32)
        return cls(arr, chunk_size=chunk_size)

    def reset(self, instruction: str) -> None:
        pass

    def predict_chunk(
        self,
        rgb: np.ndarray,
        state: np.ndarray,
        instruction: str,
        step_idx: int,
    ) -> np.ndarray:
        t = len(self.actions_ref)
        if step_idx >= t:
            last = self.actions_ref[-1].copy()
            last[:3] = 0.0  # stop moving once replay finishes
            return np.repeat(last[None, :], self.chunk_size, axis=0)
        end = min(t, step_idx + self.chunk_size)
        chunk = self.actions_ref[step_idx:end].copy()
        if len(chunk) < self.chunk_size:
            pad = chunk[-1].copy()
            pad[:3] = 0.0
            chunk = np.vstack([chunk, np.repeat(pad[None, :], self.chunk_size - len(chunk), axis=0)])
        return chunk


class HttpChunkPolicy:
    """Thin HTTP client calling an external GPU inference server (ACT or GR00T in its own venv)."""

    def __init__(self, url: str, *, timeout_s: float = 30.0):
        self.base_url = url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def reset(self, instruction: str) -> None:
        payload = json.dumps({"instruction": instruction}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/reset",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            resp.read()

    def predict_chunk(
        self,
        rgb: np.ndarray,
        state: np.ndarray,
        instruction: str,
        step_idx: int,
    ) -> np.ndarray:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=92)
        payload = json.dumps(
            {
                "rgb_jpeg_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                "state": np.asarray(state, dtype=np.float32).tolist(),
                "instruction": instruction,
                "step_idx": int(step_idx),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/predict",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        arr = np.asarray(data["actions"], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr


class _MemoryMotionSource:
    """Minimal in-memory motion source stub so TrackingPolicyRaw runs without ExternalMotionSource/files."""

    def __init__(self, default_clip: dict):
        self.motions = {"default": default_clip}

    def on_fade_in(self) -> None:
        pass

    def on_fade_out(self) -> None:
        pass

    def deactivate(self) -> None:
        pass

    def post_step(self) -> None:
        pass


class _StubController:
    """Lightweight in-process controller state matching what TrackingPolicyRaw's obs modules read."""

    def __init__(self, spec: dict, wire_initial: np.ndarray):
        from common.utils import DictToClass

        action = spec["action"]
        self.config = DictToClass(
            {
                "policy_joint_names": list(WIRE_JOINTS),
                "control_freq": 50,
                "default_qpos": list(action["default_joint_pos"]),
                "init_qpos": wire_initial.tolist(),
                "kps": list(action["kps"]),
                "kds": list(action["kds"]),
            }
        )
        self.dof_size = len(WIRE_JOINTS)
        self.default_qpos = np.asarray(action["default_joint_pos"], dtype=np.float32)
        self.kps_wire = np.asarray(action["kps"], dtype=np.float32)
        self.kds_wire = np.asarray(action["kds"], dtype=np.float32)
        self.kps_canon = self.kps_wire[list(WIRE_TO_CANONICAL)].astype(np.float64)
        self.kds_canon = self.kds_wire[list(WIRE_TO_CANONICAL)].astype(np.float64)

        self.qj = wire_initial.astype(np.float32).copy()
        self.dqj = np.zeros(self.dof_size, dtype=np.float32)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.gyro = np.zeros(3, dtype=np.float32)
        self.linacc = np.zeros(3, dtype=np.float32)
        self.cmd_q = wire_initial.astype(np.float32).copy()
        self.low_state = {"q": self.qj, "dq": self.dqj}
        self.last_state_receive_time_ns = 0


class InProcessHEFT:
    """Exact 50 Hz HITCH HEFT ONNX balance & motion-tracking controller running in-process."""

    def __init__(self, initial_pose: np.ndarray, checkpoint: Path = CHECKPOINT):
        ctrl_src = str(CONTROLLER / "src")
        if ctrl_src not in sys.path:
            sys.path.insert(0, ctrl_src)
        import types

        # common.utils imports linuxfd only for deploy.py's real-time timer; stub it when absent
        sys.modules.setdefault("linuxfd", types.ModuleType("linuxfd"))
        from common.utils import DictToClass
        from runtime.policy import TrackingPolicyRaw

        bundle = Path(checkpoint).resolve()
        spec = load_bundle(bundle)
        action = spec["action"]
        initial = np.asarray(initial_pose, dtype=np.float64)
        wire_initial = initial[7:][list(CANONICAL_TO_WIRE)].astype(np.float32)
        self.ctrl = _StubController(spec, wire_initial)

        observation = dict(spec["observation"])
        target = observation.pop("target_joint")
        compliance = observation.pop("compliance")
        tracking_dict = {
            **observation,
            "target_joint_include_diff": target["layout"] == "full",
            "use_compliance_flag_obs": compliance["enabled"],
            "compliance_flag_value": compliance["value"],
            "compliance_flag_threshold": compliance["threshold"],
            "_config_dir": str(bundle),
            "policy_path": str(bundle / spec["policy"]),
            "action_scale": action["scale"],
            "action_clip": action["clip"],
            "action_joint_names": list(WIRE_JOINTS),
            "dataset_joint_names": list(WIRE_JOINTS),
            "transition_steps": 0,
            "switch_tail_keep_steps": 8,
            "motion_source": {"type": "memory"},
            "motions": [],
            "motion_clips": [],
        }

        default_clip = {
            "root_pos": np.asarray(initial[:3], dtype=np.float32)[None, :],
            "root_quat": np.asarray(initial[3:7], dtype=np.float32)[None, :],
            "joint_pos": wire_initial[None, :],
        }

        class _InMemoryTrackingPolicy(TrackingPolicyRaw):
            def __init__(self_inner, name, policy_cfg, controller):
                # Bypass ExternalMotionSource / UDP / VR creation cleanly
                policy_cfg.motion_source = {"type": "udp"}
                super().__init__(name, policy_cfg, controller)
                self_inner.source = _MemoryMotionSource(default_clip)
                self_inner.motions = self_inner.source.motions

        # Suppress noisy onnx warmup prints on construction
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            # Temporarily patch UDPMotionSource inside runtime.policy so no UDP socket is opened
            import runtime.policy as rp_mod

            orig_udp = rp_mod.UDPMotionSource
            rp_mod.UDPMotionSource = lambda pol, cfg: _MemoryMotionSource(default_clip)
            try:
                self.policy = _InMemoryTrackingPolicy("tracking", DictToClass(tracking_dict), self.ctrl)
            finally:
                rp_mod.UDPMotionSource = orig_udp
        finally:
            sys.stdout = old_stdout

        self.horizon = int(max(self.policy.future_steps))
        self.reset(initial)

    def reset(self, initial_pose: np.ndarray) -> None:
        initial = np.asarray(initial_pose, dtype=np.float64)
        p0 = initial[:3].astype(np.float32)
        q0 = initial[3:7].astype(np.float32)
        j0_wire = initial[7:][list(CANONICAL_TO_WIRE)].astype(np.float32)

        self.policy.reset()
        n_init = 20
        self.policy.ref_root_pos = np.repeat(p0[None, :], n_init, axis=0)
        self.policy.ref_root_quat = np.repeat(q0[None, :], n_init, axis=0)
        self.policy.ref_joint_pos = np.repeat(j0_wire[None, :], n_init, axis=0)
        self.policy.ref_idx = 8
        self.policy.ref_len = n_init
        self.policy.current_done = False

    def set_future_reference_20hz(
        self,
        ref_pos_20hz: np.ndarray,
        ref_quat_20hz: np.ndarray,
        ref_body_q_20hz: np.ndarray,
        *,
        anchor_pos: np.ndarray,
        anchor_quat: np.ndarray,
        anchor_body_q: np.ndarray,
        reanchor_xy: bool = True,
    ) -> None:
        """Replace future reference frames (after ``ref_idx``) with a 20 Hz chunk upsampled to 50 Hz.

        Preserves the past 8 frames ``[ref_idx - 8 : ref_idx + 1]`` for HEFT's negative
        ``future_steps = [-2, -4]``, shifting history XY smoothly so there is zero C0 discontinuity.
        """
        h = len(ref_pos_20hz)
        if h == 0:
            return
        # Build knot points at t = 0.0, 0.05, 0.10, ..., h * 0.05 (20 Hz)
        t_knots = np.arange(h + 1, dtype=np.float64) / float(TARGET_FPS)
        pos_knots = np.vstack([anchor_pos[None, :], ref_pos_20hz])
        quat_knots = np.vstack([anchor_quat[None, :], ref_quat_20hz])
        # Ensure sign continuity along quaternion trajectory for SLERP
        for i in range(1, len(quat_knots)):
            if float(np.dot(quat_knots[i], quat_knots[i - 1])) < 0.0:
                quat_knots[i] = -quat_knots[i]
        body_knots = np.vstack([anchor_body_q[None, :], ref_body_q_20hz])

        # Sample at 50 Hz for t = 0.02, 0.04, ..., h * 0.05
        n_50 = max(self.horizon + 4, int(round(h * FPS / TARGET_FPS)))
        t_eval = np.clip(np.arange(1, n_50 + 1, dtype=np.float64) / float(FPS), 0.0, t_knots[-1])
        pos_50 = np.column_stack([np.interp(t_eval, t_knots, pos_knots[:, k]) for k in range(3)]).astype(np.float32)
        body_50 = np.column_stack(
            [np.interp(t_eval, t_knots, body_knots[:, k]) for k in range(body_knots.shape[1])]
        ).astype(np.float32)
        body_50_wire = body_50[:, list(CANONICAL_TO_WIRE)]

        rot_knots = Rotation.from_quat(quat_knots, scalar_first=True)
        slerp = Slerp(t_knots, rot_knots)
        quat_50 = slerp(t_eval).as_quat(scalar_first=True).astype(np.float32)

        # Keep past 8 frames up through ref_idx, shifting XY smoothly to anchor_pos[:2] if requested
        idx = int(self.policy.ref_idx)
        lo = max(0, idx - 8)
        hist_pos = self.policy.ref_root_pos[lo : idx + 1].copy()
        hist_quat = self.policy.ref_root_quat[lo : idx + 1].copy()
        hist_joint = self.policy.ref_joint_pos[lo : idx + 1].copy()
        if reanchor_xy and len(hist_pos) > 0:
            dxy = anchor_pos[:2].astype(np.float32) - hist_pos[-1, :2]
            hist_pos[:, :2] += dxy
        if len(hist_pos) > 0:
            hist_pos[-1, 2] = float(anchor_pos[2])

        self.policy.ref_root_pos = np.vstack([hist_pos, pos_50])
        self.policy.ref_root_quat = np.vstack([hist_quat, quat_50])
        self.policy.ref_joint_pos = np.vstack([hist_joint, body_50_wire])
        self.policy.ref_idx = len(hist_pos) - 1
        self.policy.ref_len = len(self.policy.ref_root_pos)
        self.policy.current_done = False

    def step(self, task: NativeTask) -> np.ndarray:
        """Run one 50 Hz HEFT inference tick and advance ``task``; returns canonical 29-D PD target."""
        q_c, dq_c, quat, gyro = task.measured()
        self.ctrl.qj[:] = q_c[list(CANONICAL_TO_WIRE)].astype(np.float32)
        self.ctrl.dqj[:] = dq_c[list(CANONICAL_TO_WIRE)].astype(np.float32)
        self.ctrl.quat[:] = np.asarray(quat, dtype=np.float32)
        self.ctrl.gyro[:] = np.asarray(gyro, dtype=np.float32)

        self.policy.update_obs()
        action_delta = self.policy.compute_action()
        target_wire = self.ctrl.default_qpos + action_delta
        self.ctrl.cmd_q[:] = target_wire
        target_canon = target_wire[list(WIRE_TO_CANONICAL)].astype(np.float64)
        task.step(target_canon, self.ctrl.kps_canon, self.ctrl.kds_canon)
        return target_canon


def run_closed_loop_episode(
    task_id: str,
    policy: ChunkPolicy,
    out_dir: Path,
    *,
    seed: int = 0,
    episode: int = 0,
    spawn_dx: float = 0.0,
    spawn_dy: float = 0.0,
    spawn_yaw_deg: float = 0.0,
    hand_name: str = "revo2",
    camera_profile: str = "zed_mini",
    replan_steps: int = 1,
    max_seconds: float | None = None,
    warmup_ticks: int = 25,
    reanchor_xy: bool = True,
    temporal_ensemble_k: float = 0.0,
    ignore_step_budget: bool = False,
    actor_type: str = "vla_closed_loop",
    checkpoint: Path = CHECKPOINT,
) -> dict:
    """Execute one closed-loop episode in LocoManiLab driven by ``policy`` (20 Hz) -> ``InProcessHEFT`` (50 Hz)."""
    os.environ["WBC_HAND"] = hand_name
    out_dir = Path(out_dir)
    sim_dir = out_dir / "sim"
    ep_dir = out_dir / "episode"
    sim_dir.mkdir(parents=True, exist_ok=True)
    ep_dir.mkdir(parents=True, exist_ok=True)

    hand = HANDS[hand_name]
    # MolmoSpacesArena rewrites a shared cleaned scene XML during __init__;
    # serialize only env construction across concurrent workers via flock.
    lock_path = Path(tempfile.gettempdir()) / "hitch_native_task_init.lock"
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            task = NativeTask(
                task_id,
                sim_dir,
                seed=seed,
                episode=episode,
                spawn_dx=spawn_dx,
                spawn_dy=spawn_dy,
                spawn_yaw_deg=spawn_yaw_deg,
                ignore_step_budget=ignore_step_budget,
            )
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    model, data = task.model, task.data
    width, height = _configure_ego_camera(model, camera_profile)
    ego_cam = _ego_camera_name(model)
    renderer = mujoco.Renderer(model, height=height, width=width)
    heft = InProcessHEFT(task.initial, checkpoint=checkpoint)
    instruction = str(task.spec.get("prompt", ""))
    policy.reset(instruction)

    max_steps_spec = int(task.spec.get("max_steps", 800))
    if max_seconds is not None:
        max_ticks = int(round(max_seconds * FPS))
    else:
        max_ticks = max_steps_spec if not ignore_step_budget else max(max_steps_spec + 400, 1600)

    qpos_rows: list[np.ndarray] = []
    qvel_rows: list[np.ndarray] = []
    time_rows: list[float] = []
    target_rows: list[np.ndarray] = []

    fallen = False
    policy_step = 0
    # Alternate 2 and 3 ticks @ 50 Hz -> exact 20 Hz average (5 ticks per 2 frames = 0.10 s)
    tick_budget_20hz = [2, 3]
    replan_steps = max(1, int(replan_steps))

    # Optional exponential temporal ensembling buffer: step_idx -> list of predicted 49-D actions
    te_buf: dict[int, list[np.ndarray]] = {}

    def _record_tick(target_canon: np.ndarray) -> None:
        qpos_rows.append(data.qpos.copy())
        qvel_rows.append(data.qvel.copy())
        time_rows.append(float(data.time))
        target_rows.append(target_canon.astype(np.float64).copy())

    try:
        # 1) Short standing warmup so HEFT boot indicator & obs history stabilize
        for _ in range(max(0, int(warmup_ticks))):
            tgt = heft.step(task)
            _record_tick(tgt)

        # 2) Closed-loop 20 Hz S1 -> 50 Hz S0 loop
        cur_chunk: np.ndarray | None = None
        chunk_offset = 0
        while len(qpos_rows) < max_ticks:
            pelvis_z = float(data.qpos[task.root_qadr + 2])
            if pelvis_z < 0.35 or not np.isfinite(data.qpos).all():
                fallen = True
                break
            if task._terminal is not None:
                break

            need_replan = (cur_chunk is None) or (chunk_offset >= replan_steps) or (chunk_offset >= len(cur_chunk))
            if need_replan:
                renderer.update_scene(data, camera=ego_cam)
                rgb = renderer.render()
                hand_q = _hand_qpos_vector(model, data.qpos, hand)
                state = ego_proprio_state(
                    data.qpos, data.qvel, task.root_qadr, task.root_vadr, task.qadr, task.vadr, hand_q
                )
                raw_chunk = np.asarray(policy.predict_chunk(rgb, state, instruction, policy_step), dtype=np.float32)
                if raw_chunk.ndim == 1:
                    raw_chunk = raw_chunk[None, :]
                if raw_chunk.ndim != 2 or raw_chunk.shape[0] == 0 or raw_chunk.shape[1] != 49:
                    raise ValueError(f"Expected non-empty [H, 49] ref-action chunk, got shape {raw_chunk.shape}")
                if not np.isfinite(raw_chunk).all():
                    raise ValueError("Policy returned non-finite action chunk")
                if temporal_ensemble_k > 0.0:
                    for k_off in range(len(raw_chunk)):
                        te_buf.setdefault(policy_step + k_off, []).append(raw_chunk[k_off])
                    # Build temporally ensembled horizon starting at policy_step
                    ens = []
                    for k_off in range(len(raw_chunk)):
                        preds = te_buf.get(policy_step + k_off, [raw_chunk[k_off]])
                        w = np.exp(-temporal_ensemble_k * np.arange(len(preds), dtype=np.float64))
                        w /= w.sum()
                        ens.append(np.sum(np.stack(preds, axis=0) * w[:, None], axis=0))
                    cur_chunk = np.asarray(ens, dtype=np.float32)
                    # Prune old keys
                    te_buf.pop(policy_step - 1, None)
                else:
                    cur_chunk = raw_chunk
                chunk_offset = 0

                # Anchor chunk at current actual robot pose (or ref cursor if open-loop xy)
                idx_r = int(heft.policy.ref_idx)
                if reanchor_xy:
                    anchor_pos = data.qpos[task.root_qadr : task.root_qadr + 3].copy()
                    anchor_quat = data.qpos[task.root_qadr + 3 : task.root_qadr + 7].copy()
                else:
                    anchor_pos = heft.policy.ref_root_pos[idx_r].astype(np.float64).copy()
                    anchor_quat = heft.policy.ref_root_quat[idx_r].astype(np.float64).copy()
                # Continue joint reference smoothly from HEFT's reference cursor (not lagging actual qpos)
                anchor_body_q = heft.policy.ref_joint_pos[idx_r][list(WIRE_TO_CANONICAL)].astype(np.float64).copy()
                ref_pos, ref_quat, ref_body_q, _ = decode_ref_chunk(cur_chunk, anchor_pos, anchor_quat)
                heft.set_future_reference_20hz(
                    ref_pos,
                    ref_quat,
                    ref_body_q,
                    anchor_pos=anchor_pos,
                    anchor_quat=anchor_quat,
                    anchor_body_q=anchor_body_q,
                    reanchor_xy=reanchor_xy,
                )

            # Apply current 20 Hz step's hand motor targets
            act_now = cur_chunk[min(chunk_offset, len(cur_chunk) - 1)]
            apply_hand_motor_vector(model, data, hand, act_now[35:49])

            n_ticks = tick_budget_20hz[policy_step % 2]
            for _ in range(n_ticks):
                if len(qpos_rows) >= max_ticks or task._terminal is not None:
                    break
                tgt = heft.step(task)
                _record_tick(tgt)

            policy_step += 1
            chunk_offset += 1
    finally:
        renderer.close()
        task.close()

    # Save standard physics log + shutdown + episode metadata
    np.savez_compressed(
        sim_dir / "physics_0000.npz",
        qpos=np.stack(qpos_rows, axis=0),
        qvel=np.stack(qvel_rows, axis=0),
        time=np.asarray(time_rows, dtype=np.float64),
        target=np.stack(target_rows, axis=0),
    )
    write_json_atomic(
        sim_dir / "shutdown.json",
        {"frames": len(qpos_rows), "sim_time": float(time_rows[-1]) if time_rows else 0.0, "dropped_log_frames": 0},
    )
    bench_path = sim_dir / "benchmark_result.json"
    bench = json.loads(bench_path.read_text()) if bench_path.is_file() else {}
    ep_meta = {
        "task": task_id,
        "seed": seed,
        "episode": episode,
        "spawn_dx": spawn_dx,
        "spawn_dy": spawn_dy,
        "spawn_yaw_deg": spawn_yaw_deg,
        "hand": hand_name,
        "camera": camera_profile,
        "actor_type": actor_type,
        "execution_mode": actor_type,
        "perception_mode": "visual_only",
        "tool_surface": "closed_loop_vla",
        "instruction": instruction,
        "frames": len(qpos_rows),
        "policy_steps": policy_step,
        "fallen": fallen,
        "native_success": bool(bench.get("success", False)),
        "genuine_success": bool(bench.get("genuine", False)),
        "sim_dir": str(sim_dir),
    }
    write_json_atomic(ep_dir / "episode.json", ep_meta)
    return ep_meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, help="LocoManiLab task ID")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--spawn-dx", type=float, default=0.0)
    p.add_argument("--spawn-dy", type=float, default=0.0)
    p.add_argument("--spawn-yaw-deg", type=float, default=0.0)
    p.add_argument("--hand", default="revo2")
    p.add_argument("--camera", default="zed_mini")
    p.add_argument("--replay-sim-dir", type=Path, default=None, help="Replay recorded actions_ref from a sim dir")
    p.add_argument("--replay-parquet", type=Path, default=None, help="Replay recorded actions_ref from a parquet file")
    p.add_argument("--policy-url", default=None, help="HTTP URL of a running ACT/GR00T chunk policy server")
    p.add_argument("--replan-steps", type=int, default=1, help="20 Hz steps between replans")
    p.add_argument("--chunk-size", type=int, default=20, help="Chunk horizon for ReplayPolicy")
    p.add_argument("--temporal-ensemble-k", type=float, default=0.0, help="Exponential weight k (>0 enables TE)")
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--warmup-ticks", type=int, default=25)
    p.add_argument("--no-reanchor-xy", action="store_true")
    p.add_argument("--ignore-step-budget", action="store_true")
    p.add_argument("--verify", action="store_true", help="Run layered V0-V4+V_vis+V_pace verifier after rollout")
    args = p.parse_args()

    if args.replay_sim_dir is not None:
        policy: ChunkPolicy = ReplayPolicy.from_sim_dir(
            args.replay_sim_dir, hand_name=args.hand, camera_profile=args.camera, chunk_size=args.chunk_size
        )
        actor_type = "replay_smoke"
    elif args.replay_parquet is not None:
        policy = ReplayPolicy.from_parquet(args.replay_parquet, chunk_size=args.chunk_size)
        actor_type = "replay_smoke"
    elif args.policy_url is not None:
        policy = HttpChunkPolicy(args.policy_url)
        actor_type = "vla_closed_loop"
    else:
        p.error("specify one of --replay-sim-dir, --replay-parquet, or --policy-url")

    res = run_closed_loop_episode(
        args.task,
        policy,
        args.out_dir,
        seed=args.seed,
        episode=args.episode,
        spawn_dx=args.spawn_dx,
        spawn_dy=args.spawn_dy,
        spawn_yaw_deg=args.spawn_yaw_deg,
        hand_name=args.hand,
        camera_profile=args.camera,
        replan_steps=args.replan_steps,
        max_seconds=args.max_seconds,
        warmup_ticks=args.warmup_ticks,
        reanchor_xy=not args.no_reanchor_xy,
        temporal_ensemble_k=args.temporal_ensemble_k,
        ignore_step_budget=args.ignore_step_budget,
        actor_type=actor_type,
    )
    if args.verify:
        from wbc.eval.verifier import verify

        verdict = verify(
            Path(res["sim_dir"]),
            episode_dir=args.out_dir / "episode",
            hand_name=args.hand,
            camera_profile=args.camera,
        )
        write_json_atomic(args.out_dir / "episode" / "verdict.json", verdict)
        res["verdict"] = {
            "passed_vla": verdict["passed_vla"],
            "v1": verdict["v1_goal"]["passed"],
            "v2": verdict["v2_process"]["passed"],
            "v3": verdict["v3_safety"]["passed"],
            "v_vis": verdict["v_vis"]["passed"],
            "v_pace": verdict["v_pace"]["passed"],
            "failure_reasons": verdict["failure_reasons"],
        }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
