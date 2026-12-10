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
from wbc.eval.spec import from_scene_spec, load_task_spec
from wbc.eval.verifier import verify
from wbc.paths import INITIAL_REFERENCE, PROJECT
from wbc.robot.hands import HANDS
from wbc.robot.model import hold_fingers, set_robot_pose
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
        "self_report": {"success": claimed_success, "summary": "test"} if claimed_success is not None else None,
    }
    (ep_dir / "episode.json").write_text(json.dumps(ep))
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


if __name__ == "__main__":
    unittest.main()
