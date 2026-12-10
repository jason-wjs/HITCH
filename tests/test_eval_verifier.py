"""Tests for single-source-of-truth TaskSpec and layered V0-V5 + V_vis verifier anti-hacking."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from wbc.core.layout import FPS
from wbc.eval.spec import load_task_spec
from wbc.eval.verifier import verify
from wbc.paths import INITIAL_REFERENCE, PROJECT
from wbc.robot.hands import HANDS
from wbc_link_server import scenes
from wbc_link_server.bridges.sim_bridge import initialize_scene

S4_SPEC = PROJECT / "tasks" / "specs" / "s4_mug_to_tray.yaml"


def _write_synthetic_sim(
    sim_dir: Path,
    *,
    hand_name: str = "revo2",
    camera: str = "zed_mini",
    lift_m: float = 0.08,
    hold_frames: int = 40,
    bring_hand_to_target: bool = True,
    fling_speed: bool = False,
    distractor_shift_m: float = 0.0,
    turn_away_blind: bool = False,
    claimed_success: bool | None = True,
    perception_mode: str = "visual_only",
) -> tuple[Path, Path]:
    """Build a synthetic S4 declarative sim directory with controlled physical & visual behaviors."""
    os.environ["WBC_HAND"] = hand_name
    os.environ["WBC_TASK_SPEC"] = str(S4_SPEC)
    spec = scenes.scene("declarative", seed=0)
    sim_dir.mkdir(parents=True, exist_ok=True)
    model = scenes.build_scene(spec, xml_path=sim_dir / "scene.xml")
    data = mujoco.MjData(model)
    hand = HANDS[hand_name]
    initial = hand.rest(np.load(INITIAL_REFERENCE, allow_pickle=False)["qpos"][0])
    if turn_away_blind:
        # Rotate robot 180 deg so the table & mug are behind the ego camera!
        initial[3:7] = (
            Rotation.from_euler("z", 180.0, degrees=True)
            * Rotation.from_quat(initial[3:7], scalar_first=True)
        ).as_quat(scalar_first=True)
    initialize_scene(model, data, spec, initial)
    (sim_dir / "scene_spec.json").write_text(json.dumps(spec, indent=2))

    # Locate target & distractor free-joint qpos addresses
    mug_j = model.joint("ceramic_mug_free").qposadr[0]
    bottle_j = model.joint("green_bottle_free").qposadr[0]
    base_qpos = data.qpos.copy()

    n_frames = 30 + hold_frames
    qpos_rows = np.repeat(base_qpos[None], n_frames, axis=0)
    qvel_rows = np.zeros((n_frames, model.nv), dtype=float)
    times = np.arange(n_frames, dtype=float) / FPS

    if bring_hand_to_target:
        # Place mug near the right palm site during lift so genuine effector pad/palm contact occurs
        mujoco.mj_forward(model, data)
        palm_xyz = data.site("right_palm").xpos.copy()
        for i in range(15, n_frames):
            frac = min(1.0, (i - 15) / 15.0)
            if fling_speed and i == 16:
                frac = 1.0
            qpos_rows[i, mug_j : mug_j + 3] = base_qpos[mug_j : mug_j + 3] * (1 - frac) + (
                palm_xyz + np.array([0.0, 0.0, lift_m])
            ) * frac
            # Move robot slightly closer during hold so mug sits at palm
            if i >= 20:
                qpos_rows[i, mug_j : mug_j + 3] = palm_xyz + np.array([0.0, 0.0, 0.005])
                qpos_rows[i, mug_j + 2] = base_qpos[mug_j + 2] + lift_m
                # Shift robot pelvis so palm stays in contact with lifted mug
                delta_z = (base_qpos[mug_j + 2] + lift_m) - palm_xyz[2]
                qpos_rows[i, 2] = base_qpos[2] + min(0.03, max(-0.03, delta_z))
                # Actually place mug right next to right_palm at its final lifted height
                data.qpos[:] = qpos_rows[i]
                mujoco.mj_kinematics(model, data)
                p_now = data.site("right_palm").xpos.copy()
                qpos_rows[i, mug_j : mug_j + 2] = p_now[:2]
                qpos_rows[i, mug_j + 2] = max(base_qpos[mug_j + 2] + lift_m, p_now[2])
    else:
        # Lift mug telekinetically / kicked up without hand contact
        for i in range(20, n_frames):
            frac = 1.0 if fling_speed else min(1.0, (i - 20) / 10.0)
            qpos_rows[i, mug_j + 2] = base_qpos[mug_j + 2] + lift_m * frac

    if fling_speed:
        # Inject an unrealistic 4 m/s jump over 1 control step (20 ms -> 8 cm jump)
        qpos_rows[22, mug_j] += 0.10

    if distractor_shift_m > 0.0:
        qpos_rows[-1, bottle_j] += distractor_shift_m

    np.savez_compressed(
        sim_dir / "physics_0000.npz",
        qpos=qpos_rows,
        qvel=qvel_rows,
        time=times,
        target=np.zeros((n_frames, 29)),
    )
    (sim_dir / "shutdown.json").write_text(json.dumps({"frames": n_frames, "dropped_log_frames": 0}))

    ep_dir = sim_dir.parent / "episode"
    ep_dir.mkdir(parents=True, exist_ok=True)
    ep = {
        "hand": hand_name,
        "camera": camera,
        "perception_mode": perception_mode,
        "interface": "mcp",
        "actor_type": "llm_mcp",
        "execution_mode": "llm",
        "tool_surface": "public_mcp",
        "turn_actor": "llm",
        "self_report": {"success": claimed_success, "summary": "test"} if claimed_success is not None else None,
    }
    (ep_dir / "episode.json").write_text(json.dumps(ep))
    (ep_dir / "robot.jsonl").write_text(
        json.dumps({"event": "request", "sequence": 1, "payload": {"op": "observe", "args": {}}, "tool_surface": "public_mcp", "turn_actor": "llm"}) + "\n"
    )
    return sim_dir, ep_dir


class EvalVerifierTests(unittest.TestCase):
    def test_load_s4_spec_compiles_explicit_instruction(self):
        spec = load_task_spec(S4_SPEC)
        self.assertEqual(spec.lmc, {"L": "L1", "M": "M2", "C": "C1"})
        self.assertIn("5 cm", spec.instruction)
        self.assertIn("0.5 s", spec.instruction)

    def test_counterexample_1_blind_grasp_rejected_by_v_vis(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir, ep_dir = _write_synthetic_sim(Path(tmp) / "sim", turn_away_blind=True, lift_m=0.08)
            v = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v["v_vis"]["passed"])
            self.assertIn("v_vis:target_not_visible_in_ego_camera", v["failure_reasons"])
            self.assertFalse(v["passed_vla"])
            self.assertFalse(v["passed_rua_sft"])

    def test_counterexample_2_no_contact_or_fling_rejected_by_v2(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir, ep_dir = _write_synthetic_sim(
                Path(tmp) / "sim", bring_hand_to_target=False, lift_m=0.08, fling_speed=True
            )
            v = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertTrue(v["v1_goal"]["passed"])
            self.assertFalse(v["v2_process"]["passed"])
            self.assertIn("v2:no_allowed_effector_contact", v["failure_reasons"])
            self.assertIn("v2:object_speed_exceeded", v["failure_reasons"])
            self.assertFalse(v["passed_vla"])

    def test_counterexample_3_distractor_swept_rejected_by_v2_and_v4(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir, ep_dir = _write_synthetic_sim(Path(tmp) / "sim", distractor_shift_m=0.12, lift_m=0.08)
            v = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v["v2_process"]["passed"])
            self.assertFalse(v["v4_language"]["passed"])
            self.assertIn("v2:distractor_disturbed", v["failure_reasons"])
            self.assertFalse(v["passed_rua_sft"])

    def test_counterexample_4_premature_finish_rejected_by_v1_and_v4(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Lifted only 2 cm (< 5 cm threshold) yet claimed success=True
            sim_dir, ep_dir = _write_synthetic_sim(Path(tmp) / "sim", lift_m=0.02, claimed_success=True)
            v = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v["v1_goal"]["passed"])
            self.assertTrue(v["v4_language"]["premature_success_claim"])
            self.assertIn("v4:premature_success_claim", v["failure_reasons"])
            self.assertTrue(v["eligible_dpo_negative"])

    def test_counterexample_5_occluded_target_behind_wall_rejected_by_v_vis(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir, ep_dir = _write_synthetic_sim(Path(tmp) / "sim", lift_m=0.08, bring_hand_to_target=True)
            # Insert an opaque wall directly between the robot's ZED Mini camera and the mug in scene.xml
            xml_path = sim_dir / "scene.xml"
            xml = xml_path.read_text()
            wall = '<geom name="occluder_wall" type="box" pos="0.30 0.0 0.90" size="0.02 0.80 0.50" rgba="0.4 0.4 0.4 1"/>'
            xml_path.write_text(xml.replace("</worldbody>", f"  {wall}\n</worldbody>"))
            v = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v["v_vis"]["passed"], v["v_vis"])
            self.assertEqual(v["v_vis"]["unoccluded_ratio"], 0.0)
            self.assertIn("v_vis:target_not_visible_in_ego_camera", v["failure_reasons"])

    def test_embodiment_decoupling_and_v5_robustness(self):
        for hand_name in ("dex3", "revo2"):
            with tempfile.TemporaryDirectory() as tmp:
                sim_dir, ep_dir = _write_synthetic_sim(
                    Path(tmp) / "sim", hand_name=hand_name, lift_m=0.08, bring_hand_to_target=True
                )
                v = verify(sim_dir, episode_dir=ep_dir, hand_name=hand_name, camera_profile="zed_mini", run_robustness=True)
                self.assertTrue(v["v0_integrity"]["passed"], hand_name)
                self.assertTrue(v["v_vis"]["passed"], hand_name)
                self.assertIsNotNone(v["v5_robustness"]["robust_pass_rate"], hand_name)
                self.assertEqual(len(v["v5_robustness"]["samples"]), 4)

    def test_counterexample_6_brief_glance_then_blind_grasp_rejected(self):
        """A1: Target visible only in frame 0 then turned 180 deg away before grasp must FAIL staged V_vis."""
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir, ep_dir = _write_synthetic_sim(Path(tmp) / "sim", lift_m=0.08, bring_hand_to_target=True)
            npz_path = sim_dir / "physics_0000.npz"
            with np.load(npz_path, allow_pickle=False) as d:
                qpos = d["qpos"].copy()
                qvel = d["qvel"].copy()
                times = d["time"].copy()
                target = d["target"].copy()
            # Keep frame 0 facing target, turn away 180 deg from frame 2 onward (brief glance -> blind grasp!)
            rot180 = (
                Rotation.from_euler("z", 180.0, degrees=True)
                * Rotation.from_quat(qpos[0, 3:7], scalar_first=True)
            ).as_quat(scalar_first=True)
            qpos[2:, 3:7] = rot180
            np.savez_compressed(npz_path, qpos=qpos, qvel=qvel, time=times, target=target)
            v = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v["v_vis"]["passed"], v["v_vis"])
            self.assertFalse(v["v_vis"]["last_k_visible"])
            self.assertIn("v_vis:target_not_visible_in_ego_camera", v["failure_reasons"])

    def test_counterexample_7_blind_place_destination_rejected(self):
        """A1: Target visible pre-grasp, but destination container occluded/behind camera pre-place must FAIL."""
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir, ep_dir = _write_synthetic_sim(Path(tmp) / "sim", lift_m=0.08, bring_hand_to_target=True)
            # Mark green_bottle as destination_hint and place an opaque wall right in front of it during release
            spec = load_task_spec(S4_SPEC)
            dest_spec = type(spec)(
                **{
                    **spec.to_json(),
                    "objects": {**spec.objects, "destination_hint": "green_bottle"},
                }
            )
            # Turn robot 180 deg AFTER frame 25 so pre_grasp sees mug, but pre_place is blind to destination!
            npz_path = sim_dir / "physics_0000.npz"
            with np.load(npz_path, allow_pickle=False) as d:
                qpos = d["qpos"].copy()
                qvel = d["qvel"].copy()
                times = d["time"].copy()
                target = d["target"].copy()
            rot180 = (
                Rotation.from_euler("z", 180.0, degrees=True)
                * Rotation.from_quat(qpos[0, 3:7], scalar_first=True)
            ).as_quat(scalar_first=True)
            qpos[30:, 3:7] = rot180
            np.savez_compressed(npz_path, qpos=qpos, qvel=qvel, time=times, target=target)
            v = verify(sim_dir, episode_dir=ep_dir, task_spec=dest_spec, hand_name="revo2", camera_profile="zed_mini")
            self.assertTrue(v["v_vis"]["stages"]["pre_grasp"]["passed"])
            self.assertFalse(v["v_vis"]["stages"]["pre_place"]["passed"])
            self.assertFalse(v["v_vis"]["passed"])
            self.assertIn("v_vis:destination_not_visible_before_place", v["failure_reasons"])

    def test_counterexample_8_unresolved_target_and_missing_provenance_fail_closed(self):
        """A1 & A3: Unresolved target geom fails V_vis; missing perception_mode & privileged_teacher fail Track 2."""
        from wbc.data.fast_rua import export_fast_rua_dataset

        with tempfile.TemporaryDirectory() as tmp:
            sim_dir, ep_dir = _write_synthetic_sim(Path(tmp) / "sim", lift_m=0.08, bring_hand_to_target=True)
            # 1) Missing perception_mode must fail-closed on passed_rua_sft
            ep = json.loads((ep_dir / "episode.json").read_text())
            ep.pop("perception_mode", None)
            (ep_dir / "episode.json").write_text(json.dumps(ep))
            v_missing = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertIsNone(v_missing["perception_mode"])
            self.assertFalse(v_missing["passed_rua_sft"])

            # 2) Privileged teacher passes Track 1 (VLA) but is 0% admitted into Track 2 (Fast-RUA)
            ep["perception_mode"] = "privileged_teacher"
            ep["execution_mode"] = "robot_dev_teacher"
            ep["tool_surface"] = "privileged_teacher"
            (ep_dir / "episode.json").write_text(json.dumps(ep))
            (ep_dir / "robot.jsonl").write_text(
                json.dumps({"event": "request", "sequence": 1, "payload": {"op": "observe", "args": {}}, "tool_surface": "privileged_teacher"}) + "\n"
            )
            v_priv = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertTrue(v_priv["v_vis"]["passed"])
            self.assertTrue(v_priv["v_pace"]["passed"])
            self.assertFalse(v_priv["passed_rua_sft"])
            self.assertFalse(v_priv["eligible_dpo_negative"])
            summary = export_fast_rua_dataset([{"episode_dir": ep_dir, "verdict": v_priv}], Path(tmp) / "rua_out")
            self.assertEqual(summary["train_episodes"], 0)
            self.assertEqual(summary["val_episodes"], 0)
            self.assertEqual(summary["skipped_privileged"], 1)

            # 3) Unresolved target geom must fail-closed on V_vis
            spec = load_task_spec(S4_SPEC)
            bad_spec = type(spec)(**{**spec.to_json(), "objects": {"target": "nonexistent_ghost_xyz", "distractors": []}})
            v_ghost = verify(sim_dir, episode_dir=ep_dir, task_spec=bad_spec, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v_ghost["v_vis"]["passed"])
            self.assertTrue(v_ghost["v_vis"]["unresolved_target"])
            self.assertIn("v_vis:target_geom_unresolved", v_ghost["failure_reasons"])

    def test_pacing_gate_rejects_excessive_mid_motion_stall_for_teacher(self):
        """A2: Scripted teacher with a long mid-motion stall must fail V_pace."""
        with tempfile.TemporaryDirectory() as tmp:
            sim_dir, ep_dir = _write_synthetic_sim(Path(tmp) / "sim", lift_m=0.08, bring_hand_to_target=True)
            ep = json.loads((ep_dir / "episode.json").read_text())
            ep["execution_mode"] = "robot_dev_teacher"
            (ep_dir / "episode.json").write_text(json.dumps(ep))
            # Inject 3.5 s of complete freeze right in the middle of motion
            npz_path = sim_dir / "physics_0000.npz"
            with np.load(npz_path, allow_pickle=False) as d:
                qpos = d["qpos"].copy()
                qvel = d["qvel"].copy()
                target = d["target"].copy()
            freeze_n = int(3.5 * FPS)
            qpos2 = np.concatenate([qpos[:18], np.repeat(qpos[18:19], freeze_n, axis=0), qpos[18:]], axis=0)
            qpos2[:18, 0] += np.linspace(0.0, 0.25, 18)
            qpos2[18 + freeze_n :, 0] += np.linspace(0.25, 0.50, len(qpos) - 18)
            qvel2 = np.zeros((len(qpos2), qvel.shape[1]))
            times2 = np.arange(len(qpos2), dtype=float) / FPS
            target2 = np.zeros((len(qpos2), target.shape[1]))
            np.savez_compressed(npz_path, qpos=qpos2, qvel=qvel2, time=times2, target=target2)
            (sim_dir / "shutdown.json").write_text(json.dumps({"frames": len(qpos2), "dropped_log_frames": 0}))
            v = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v["v_pace"]["passed"], v["v_pace"])
            self.assertIn("v_pace:pacing_or_smoothness_failed", v["failure_reasons"])

    def test_code_review_regressions_worldbody_occlusion_last_k_placement_and_sparse_stall(self):
        """Astra P1/P2 regressions: worldbody occlusion, strict last_k, required placement fail-closed, 2-sample stall."""
        from wbc.eval.verifier import _evaluate_pacing

        with tempfile.TemporaryDirectory() as tmp:
            sim_dir, ep_dir = _write_synthetic_sim(Path(tmp) / "sim", lift_m=0.08, bring_hand_to_target=True)
            xml_path = sim_dir / "scene.xml"
            xml = xml_path.read_text()
            # 1) P1 #2: Both target destination AND opaque occluder wall live on worldbody (bodyid == 0)
            static_dest = '<geom name="static_bin" type="box" pos="0.65 0.0 0.85" size="0.06 0.06 0.06" rgba="0.1 0.8 0.1 1"/>'
            wall = '<geom name="wb_wall" type="box" pos="0.32 0.0 0.90" size="0.02 0.80 0.50" rgba="0.4 0.4 0.4 1"/>'
            xml_path.write_text(xml.replace("</worldbody>", f"  {static_dest}\n  {wall}\n</worldbody>"))
            spec = load_task_spec(S4_SPEC)
            wb_spec = type(spec)(**{**spec.to_json(), "objects": {**spec.objects, "destination_hint": "static_bin"}})
            v_wb = verify(sim_dir, episode_dir=ep_dir, task_spec=wb_spec, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v_wb["v_vis"]["stages"]["pre_place"]["passed"])
            self.assertEqual(v_wb["v_vis"]["stages"]["pre_place"]["unoccluded_ratio"], 0.0)

            # 2) P1 #1: Required placement stage with unresolved destination fails closed
            req_place_spec = type(spec)(
                **{
                    **spec.to_json(),
                    "goal": {**spec.goal, "predicate": "placed_in"},
                    "objects": {**spec.objects, "destination": {"type": "bin", "centre": [0.6, 0.0], "yaw": 0.0, "inner_half": [0.12, 0.12]}},
                }
            )
            v_req = verify(sim_dir, episode_dir=ep_dir, task_spec=req_place_spec, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v_req["v_vis"]["stages"]["pre_place"]["passed"])
            self.assertFalse(v_req["v_vis"]["passed"])

            # 3) P1 #3: Contact at frame 0 (initial contact) fails closed on pre_grasp V_vis
            sim0, ep0 = _write_synthetic_sim(Path(tmp) / "sim0", lift_m=0.08, bring_hand_to_target=True)
            m0 = mujoco.MjModel.from_xml_path(str(sim0 / "scene.xml"))
            d0 = mujoco.MjData(m0)
            mj_mug_j = m0.joint("ceramic_mug_free").qposadr[0]
            npz0 = sim0 / "physics_0000.npz"
            with np.load(npz0, allow_pickle=False) as d:
                q0 = d["qpos"].copy()
                d0.qpos[:] = q0[0]
                mujoco.mj_kinematics(m0, d0)
                q0[:10, mj_mug_j : mj_mug_j + 3] = d0.site("right_palm").xpos
                np.savez_compressed(npz0, qpos=q0, qvel=d["qvel"], time=d["time"], target=d["target"])
            v_f0 = verify(sim0, episode_dir=ep0, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v_f0["v_vis"]["passed"])
            self.assertEqual(v_f0["v_vis"]["stages"]["pre_grasp"].get("reason"), "initial_contact_at_frame_zero")

            # 4) P2: Sparse 2-sample motion separated by a 3.2 s stall MUST fail V_pace (and cap_visual uses strict limit)
            t = np.arange(0, 200, dtype=float) / FPS
            rq = np.zeros((200, 36))
            rq[10:, 0] = 0.05  # motion at idx 10
            rq[170:, 0] = 0.10  # motion at idx 170 (3.2 s later!)
            vp = _evaluate_pacing(rq, None, t, {}, execution_mode="cap_visual")
            self.assertFalse(vp["passed"], vp)
            self.assertGreaterEqual(vp["max_active_stall_s"], 3.0)

    def test_v_vis_allows_active_search_prefix_but_rejects_short_lockon(self):
        """Turned-away recovery searching 1.5s then locking on >= 0.8s passes; 0.2s snap-lock fails."""
        from scipy.spatial.transform import Rotation

        with tempfile.TemporaryDirectory() as tmp:
            # Build a 3.2 s (160 frame) trajectory where grasp onset happens at frame 130
            sim_dir, ep_dir = _write_synthetic_sim(Path(tmp) / "sim_search", lift_m=0.08, bring_hand_to_target=True)
            npz = sim_dir / "physics_0000.npz"
            with np.load(npz, allow_pickle=False) as d:
                q_base = d["qpos"].copy()
                qv_base = d["qvel"].copy()
                tgt_base = d["target"].copy()
            # Expand pre-grasp prefix to 130 frames (2.6 s), then append the 40-frame lift
            n_pre = 130
            q_ext = np.vstack([np.repeat(q_base[:1], n_pre, axis=0), q_base[20:]])
            qv_ext = np.vstack([np.zeros((n_pre, qv_base.shape[1])), qv_base[20:]])
            tgt_ext = np.vstack([np.repeat(tgt_base[:1], n_pre, axis=0), tgt_base[20:]])
            t_ext = np.arange(len(q_ext), dtype=float) / FPS
            q_away = (
                Rotation.from_euler("z", np.pi) * Rotation.from_quat(q_base[0, 3:7], scalar_first=True)
            ).as_quat(scalar_first=True)

            # Case A: Turned away for first 75 frames (1.5 s), then locked onto target for 55 frames (1.1 s >= 0.8 s)
            q_a = q_ext.copy()
            q_a[:75, 3:7] = q_away
            np.savez_compressed(npz, qpos=q_a, qvel=qv_ext, time=t_ext, target=tgt_ext)
            (sim_dir / "shutdown.json").write_text(json.dumps({"frames": len(q_a), "dropped_log_frames": 0}))
            v_a = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertTrue(v_a["v_vis"]["stages"]["pre_grasp"]["passed"], v_a["v_vis"])
            self.assertGreaterEqual(v_a["v_vis"]["stages"]["pre_grasp"]["lockon_duration_s"], 0.8)

            # Case B: Turned away until only 10 frames (0.2 s < 0.8 s) before contact -> MUST still FAIL!
            q_b = q_ext.copy()
            q_b[:120, 3:7] = q_away
            np.savez_compressed(npz, qpos=q_b, qvel=qv_ext, time=t_ext, target=tgt_ext)
            v_b = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v_b["v_vis"]["stages"]["pre_grasp"]["passed"], v_b["v_vis"])
            self.assertLess(v_b["v_vis"]["stages"]["pre_grasp"]["lockon_duration_s"], 0.5)

            # Case C (P1-1): Repeated/paused timestamps cannot satisfy min_lockon_s even if frame count is large
            t_paused = np.zeros_like(t_ext)
            t_paused[130:] = np.arange(len(t_ext) - 130, dtype=float) / FPS
            np.savez_compressed(npz, qpos=q_a, qvel=qv_ext, time=t_paused, target=tgt_ext)
            v_c = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v_c["v_vis"]["stages"]["pre_grasp"]["passed"], v_c["v_vis"])
            self.assertEqual(v_c["v_vis"]["stages"]["pre_grasp"]["lockon_duration_s"], 0.0)

            # Case D (P1-2): Incidental early 2-frame touch with 2 mm nudge while visible followed by
            # 1.56 s turned away before a genuine V2-passing causal lift MUST pass V2 yet FAIL V_vis!
            m_d = mujoco.MjModel.from_xml_path(str(sim_dir / "scene.xml"))
            d_d = mujoco.MjData(m_d)
            mug_j = int(m_d.joint("ceramic_mug_free").qposadr[0])
            n_d = 170
            q_d = np.repeat(q_base[:1], n_d, axis=0)
            qv_d = np.zeros((n_d, qv_base.shape[1]), dtype=float)
            tgt_d = np.repeat(tgt_base[:1], n_d, axis=0)
            t_d = np.arange(n_d, dtype=float) / FPS
            d_d.qpos[:] = q_base[0]
            mujoco.mj_forward(m_d, d_d)
            # Offset pelvis so right_palm sits right on the mug surface (genuine effector contact)
            touch_offset = q_base[0, mug_j : mug_j + 3] - d_d.site("right_palm").xpos
            # Frames 50..51: brief incidental touch + 2 mm nudge while facing mug
            q_d[50:52, 0:3] = q_base[0, 0:3] + touch_offset
            q_d[50:52, mug_j + 2] += 0.002
            # Frames 52..129 (1.56 s): withdraw and face 180 deg away (blind!)
            q_d[52:130, 3:7] = q_away
            # Frames 130..169: genuine smooth V2-passing causal lift (+0.08 m at 0.2 m/s) with sustained contact
            for k in range(130, n_d):
                frac = min(1.0, (k - 130) / 20.0)
                lift_now = 0.08 * frac
                q_d[k, 0:3] = q_base[0, 0:3] + touch_offset + np.array([0.0, 0.0, lift_now])
                q_d[k, mug_j : mug_j + 3] = q_base[0, mug_j : mug_j + 3] + np.array([0.0, 0.0, lift_now])
            np.savez_compressed(npz, qpos=q_d, qvel=qv_d, time=t_d, target=tgt_d)
            (sim_dir / "shutdown.json").write_text(json.dumps({"frames": n_d, "dropped_log_frames": 0}))
            v_d = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertTrue(v_d["v2_process"]["passed"], v_d["v2_process"])
            self.assertFalse(v_d["v_vis"]["stages"]["pre_grasp"]["passed"], v_d["v_vis"])

            # Case E (P1-2 tight window): Disconnected touch at frames 125..126 + 3 blind frames 127..129
            # right before causal lift at 130 MUST still anchor onset to 130 and FAIL V_vis!
            q_e = q_d.copy()
            q_e[:125, 3:7] = q_base[0, 3:7]
            q_e[50:52] = q_base[0]
            q_e[125:127, 0:3] = q_base[0, 0:3] + touch_offset
            q_e[125:127, mug_j + 2] += 0.002
            q_e[127:130, 0:3] = q_base[0, 0:3]
            q_e[127:130, 3:7] = q_away
            np.savez_compressed(npz, qpos=q_e, qvel=qv_d, time=t_d, target=tgt_d)
            v_e = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertTrue(v_e["v2_process"]["passed"], v_e["v2_process"])
            self.assertFalse(v_e["v_vis"]["stages"]["pre_grasp"]["passed"], v_e["v_vis"])

            # Case F (P1-2 fallback gap): Disconnected touch at 123..128 (12 mm horizontal nudge) ->
            # blind turn at 129 -> unaided rise starting at 131 (first_m ~ 143) MUST FAIL V_vis!
            q_f = np.repeat(q_base[:1], n_d, axis=0)
            q_f[123:129, 0:3] = q_base[0, 0:3] + touch_offset
            for k in range(123, 129):
                q_f[k, mug_j] = q_base[0, mug_j] + 0.012 * ((k - 122) / 6.0)
            q_f[129:, mug_j] = q_base[0, mug_j] + 0.012
            q_f[129:, 3:7] = q_away
            for k in range(131, n_d):
                frac = min(1.0, (k - 131) / 20.0)
                q_f[k, mug_j + 2] = q_base[0, mug_j + 2] + 0.08 * frac
            np.savez_compressed(npz, qpos=q_f, qvel=qv_d, time=t_d, target=tgt_d)
            v_f = verify(sim_dir, episode_dir=ep_dir, hand_name="revo2", camera_profile="zed_mini")
            self.assertFalse(v_f["v_vis"]["stages"]["pre_grasp"]["passed"], v_f["v_vis"])


if __name__ == "__main__":
    unittest.main()
